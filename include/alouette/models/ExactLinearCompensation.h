// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file ExactLinearCompensation.h
 * \brief Optional model capability: exact all-modes linear explicit compensation.
 * \author Tommaso Barani
 */
#pragma once

namespace alouette {

/**
 * \brief Optional capability, independent of Model: the per-field coefficient
 *        of an exact linear explicit term the integrator adds on ALL modes,
 *        outside the dealiasing filter:
 *        `Nhat_a += coefficient * |k|^2 * Uhat_a`.
 *
 * WHY THIS IS NOT A Model VIRTUAL. Model is implemented by dynamically loaded
 * plugins compiled against this header set; adding a virtual to Model would
 * shift its vtable and break every previously built plugin binary. This
 * separate interface leaves Model's vtable untouched: a model that does not
 * inherit it simply does not provide the capability, and the integrator's
 * dynamic_cast yields nullptr -- the pre-capability behaviour, byte-identical.
 *
 * A model whose implicit `linearSymbol` carries `-coefficient * |k|^2`
 * inherits this interface and returns the matching explicit coefficient when
 * that compensation must NOT pass through the 2/3 dealiasing filter: a
 * filtered compensation cancels the implicit symbol only inside the retained
 * band, and the rejected modes (out-of-band and Nyquist) would keep the
 * implicit damping alone and decay spuriously. The integrator adds the term
 * after the density and flux terms, NOT subject to `P_a`, unfiltered,
 * on every mode; the k = 0
 * coefficient is exactly zero, so the structural mass conservation is
 * untouched. The assembled grouped-density path keeps its own transport policy
 * and never consults this capability.
 */
class ExactLinearCompensation {
 public:
  /// Polymorphic base of the optional capability.
  virtual ~ExactLinearCompensation() = default;

  /**
   * \brief The per-field coefficient of the exact all-modes linear term.
   * \param field Index of the field in the fixed field layout.
   * \return The coefficient multiplying `|k|^2 * Uhat_a`; 0 means no term
   *         for that field.
   */
  virtual double exactLinearCoefficient(int field) const = 0;
};

}  // namespace alouette
