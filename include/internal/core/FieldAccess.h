// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file FieldAccess.h
 * \brief Internal Kokkos::View accessor for Field<T> across Host and Device spaces.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "core/ExecSpace.h"

#include <complex>
#include <type_traits>

namespace alouette::detail {

/// Single internal friend of Field<T> exposing typed Kokkos views without leaking Kokkos publicly.
struct FieldAccess {
  /**
   * \brief Validate that a real field is live, unleased, and resident in Exec's space.
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field Field to validate.
   */
  template <class Exec>
  static void check(const Field<double>& field);

  /**
   * \brief Validate that a complex field is live, unleased, and resident in Exec's space.
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field Field to validate.
   */
  template <class Exec>
  static void check(const Field<std::complex<double>>& field);

  /**
   * \brief Obtain a mutable flat real view in Exec's memory space.
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field    Writable field to access (must match Exec residency).
   * \param preserve When true on Device, upload pending host staging before returning.
   * \return Flat mutable Kokkos::View over the field's local elements.
   * \throws std::logic_error If the field is read-only or inaccessible.
   */
  template <class Exec>
  static RealView<Exec> view(Field<double>& field, bool preserve = true);

  /**
   * \brief Obtain a const flat real view in Exec's memory space.
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field    Field to read (must match Exec residency).
   * \param preserve When true on Device, upload pending host staging before returning.
   * \return Flat const Kokkos::View over the field's local elements.
   */
  template <class Exec>
  static ConstRealView<Exec> view(const Field<double>& field, bool preserve = true);

  /**
   * \brief Obtain a mutable flat complex view in Exec's memory space.
   * \tparam Exec Execution space (DeviceExec; HostExec throws because Host stores std::complex<double>).
   * \param field    Writable complex field to access (must match Exec residency).
   * \param preserve When true on Device, upload pending host staging before returning.
   * \return Flat mutable Kokkos::View<Kokkos::complex<double>*> over the field's local elements.
   * \throws std::logic_error If the field is read-only or inaccessible.
   */
  template <class Exec>
  static ComplexView<Exec> view(Field<std::complex<double>>& field, bool preserve = true);

  /**
   * \brief Obtain a const flat complex view in Exec's memory space.
   * \tparam Exec Execution space (DeviceExec; HostExec throws because Host stores std::complex<double>).
   * \param field    Complex field to read (must match Exec residency).
   * \param preserve When true on Device, upload pending host staging before returning.
   * \return Flat const Kokkos::View over the field's local elements.
   */
  template <class Exec>
  static ConstComplexView<Exec> view(const Field<std::complex<double>>& field,
                                     bool preserve = true);

  /**
   * \brief Obtain a mutable portable complex span in Exec's memory space.
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field    Complex field to access (must match Exec residency).
   * \param preserve When true on Device, upload pending host staging before returning.
   * \return Mutable ComplexSpan<Exec> over the field's local elements.
   * \throws std::logic_error If the field is read-only or inaccessible.
   */
  template <class Exec>
  static ComplexSpan<Exec> complexSpan(Field<std::complex<double>>& field, bool preserve = true);

  /**
   * \brief Obtain a read-only portable complex span in Exec's memory space.
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field    Complex field to access (must match Exec residency).
   * \param preserve When true on Device, upload pending host staging before returning.
   * \return Read-only ConstComplexSpan<Exec> over the field's local elements.
   */
  template <class Exec>
  static ConstComplexSpan<Exec> constComplexSpan(const Field<std::complex<double>>& field,
                                                   bool preserve = true);

  /**
   * \brief Mark a real field as modified in Exec's space (invalidates host staging on Device).
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field Modified field.
   */
  template <class Exec>
  static void markWritten(Field<double>& field) noexcept;

  /**
   * \brief Mark a complex field as modified in Exec's space (invalidates host staging on Device).
   * \tparam Exec Execution space (HostExec or DeviceExec).
   * \param field Modified field.
   */
  template <class Exec>
  static void markWritten(Field<std::complex<double>>& field) noexcept;
};

}  // namespace alouette::detail
