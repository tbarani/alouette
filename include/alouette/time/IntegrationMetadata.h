// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file IntegrationMetadata.h
 * \brief Versioned numerical integration provenance metadata.
 * \author Tommaso Barani
 */
#pragma once

#include <string>

namespace alouette {

/** \brief Versioned numerical configuration; version zero means unavailable. */
struct IntegrationMetadata {
  static constexpr int kCurrentVersion = 1;  ///< Implemented integration schema.
  int version{0};  ///< Schema version; this build supports zero or one.
  std::string scheme;  ///< stabilized_semi_implicit, adams_bashforth_moulton, or imex_bdf2.
  std::string filter;  ///< legacy_two_thirds_v1, half_band_v1, padded_2x_v1, or none.
  double dt{0.0};  ///< Configured outer step; not a record of past advance() calls.
  int substeps{0};  ///< Configured inner updates per outer step.
  int predictor_order{0};  ///< AB order, or zero for the single-step scheme.
  int corrector_order{0};  ///< AM order, or zero for the single-step scheme.
  int corrector_steps{0};  ///< Corrector iteration count.
  std::string history;  ///< not_required or omitted_reset_required.
};

}  // namespace alouette
