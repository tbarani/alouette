// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file MaterialLaw.h
 * \brief Reusable single-source Host+Device constitutive primitives.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Field.h"
#include "alouette/core/Parameters.h"
#include "alouette/core/ScalarExpr.h"

#include <Kokkos_Macros.hpp>
#include <Kokkos_MathematicalFunctions.hpp>

#include <cfloat>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace alouette {

namespace detail {

/**
 * \brief Clamp a scalar phase variable to the unit interval `[0, 1]`.
 * \param x Input scalar value.
 * \return Value clamped to `[0, 1]`.
 */
KOKKOS_INLINE_FUNCTION double clampUnit(double x) noexcept {
  constexpr double kZero = 0.0;
  constexpr double kOne = 1.0;
  return x < kZero ? kZero : (x > kOne ? kOne : x);
}

/**
 * \brief Clamp a scalar value to the closed interval `[lo, hi]`.
 * \param x Input scalar value.
 * \param lo Lower bound.
 * \param hi Upper bound.
 * \return Value clamped to `[lo, hi]`.
 */
KOKKOS_INLINE_FUNCTION double clampRange(double x, double lo,
                                          double hi) noexcept {
  return x < lo ? lo : (x > hi ? hi : x);
}

}  // namespace detail

// =============================================================================
// 1. Interpolations
// =============================================================================

/**
 * \brief Cubic Moelans phase-field interpolation polynomial.
 * \verbatim
 *   h(phi)   = phi^2 * (3 - 2 * phi)
 *   h'(phi)  = 6 * phi * (1 - phi)
 *   h''(phi) = 6 * (1 - 2 * phi)
 * \endverbatim
 * When `clamp_input` is true, `eval` clamps `phi` to `[0, 1]` and `deriv` /
 * `deriv2` return `0` outside `[0, 1]`.
 */
struct MoelansCubic {
  bool clamp_input{false};  ///< Whether to clamp `phi` to `[0, 1]`.

  /**
   * \brief Evaluate `h(phi)`.
   * \param phi Phase-field value.
   * \return Interpolated value.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    constexpr double kTwo = 2.0;
    constexpr double kThree = 3.0;
    const double p = clamp_input ? detail::clampUnit(phi) : phi;
    return p * p * (kThree - kTwo * p);
  }

  /**
   * \brief Evaluate first derivative `h'(phi)`.
   * \param phi Phase-field value.
   * \return First derivative value.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    constexpr double kSix = 6.0;
    if (clamp_input && (phi < kZero || phi > kOne)) {
      return kZero;
    }
    return kSix * phi * (kOne - phi);
  }

  /**
   * \brief Evaluate second derivative `h''(phi)`.
   * \param phi Phase-field value.
   * \return Second derivative value.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    constexpr double kSix = 6.0;
    if (clamp_input && (phi < kZero || phi > kOne)) {
      return kZero;
    }
    return kSix * (kOne - kTwo * phi);
  }
};

static_assert(std::is_trivially_copyable_v<MoelansCubic>,
              "MoelansCubic must be trivially copyable for device capture");

/**
 * \brief Quintic Moelans phase-field interpolation polynomial.
 * \verbatim
 *   h(phi)   = phi^3 * (10 - 15 * phi + 6 * phi^2)
 *   h'(phi)  = 30 * phi^2 * (1 - phi)^2
 *   h''(phi) = 60 * phi * (1 - phi) * (1 - 2 * phi)
 * \endverbatim
 * When `clamp_input` is true, `eval` clamps `phi` to `[0, 1]` and `deriv` /
 * `deriv2` return `0` outside `[0, 1]`.
 */
struct MoelansQuintic {
  bool clamp_input{false};  ///< Whether to clamp `phi` to `[0, 1]`.

  /**
   * \brief Evaluate `h(phi)`.
   * \param phi Phase-field value.
   * \return Interpolated value.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    constexpr double kSix = 6.0;
    constexpr double kTen = 10.0;
    constexpr double kMinusFifteen = -15.0;
    const double p = clamp_input ? detail::clampUnit(phi) : phi;
    return p * p * p * (kTen + p * (kMinusFifteen + kSix * p));
  }

  /**
   * \brief Evaluate first derivative `h'(phi)`.
   * \param phi Phase-field value.
   * \return First derivative value.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    constexpr double kThirty = 30.0;
    if (clamp_input && (phi < kZero || phi > kOne)) {
      return kZero;
    }
    const double one_m_p = kOne - phi;
    return kThirty * phi * phi * one_m_p * one_m_p;
  }

  /**
   * \brief Evaluate second derivative `h''(phi)`.
   * \param phi Phase-field value.
   * \return Second derivative value.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    constexpr double kSixty = 60.0;
    if (clamp_input && (phi < kZero || phi > kOne)) {
      return kZero;
    }
    return kSixty * phi * (kOne - phi) * (kOne - kTwo * phi);
  }
};

static_assert(std::is_trivially_copyable_v<MoelansQuintic>,
              "MoelansQuintic must be trivially copyable for device capture");

/**
 * \brief Linear phase-field interpolation function.
 * \verbatim
 *   h(phi)   = phi
 *   h'(phi)  = 1
 *   h''(phi) = 0
 * \endverbatim
 * When `clamp_input` is true, `eval` clamps `phi` to `[0, 1]` and `deriv`
 * returns `0` outside `[0, 1]`.
 */
struct LinearInterpolation {
  bool clamp_input{false};  ///< Whether to clamp `phi` to `[0, 1]`.

  /**
   * \brief Evaluate `h(phi)`.
   * \param phi Phase-field value.
   * \return Interpolated value.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    return clamp_input ? detail::clampUnit(phi) : phi;
  }

  /**
   * \brief Evaluate first derivative `h'(phi)`.
   * \param phi Phase-field value.
   * \return First derivative value (`1` inside `[0, 1]` or when unclamped).
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    if (clamp_input && (phi < kZero || phi > kOne)) {
      return kZero;
    }
    return kOne;
  }

  /**
   * \brief Evaluate second derivative `h''(phi)`.
   * \param phi Phase-field value.
   * \return Always `0.0`.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double phi) const noexcept {
    (void)phi;
    return 0.0;
  }
};

static_assert(
    std::is_trivially_copyable_v<LinearInterpolation>,
    "LinearInterpolation must be trivially copyable for device capture");

/**
 * \brief Multi-phase switching function across `n` order parameters.
 * \verbatim
 *   hAlpha(eta)          = eta_alpha^2 / S,    S = sum_{k=0}^{n-1} eta_k^2
 *   dh_alpha / d(eta_beta) = (2 * eta_alpha / S) * (delta_{alpha,beta}
 *                             - eta_alpha * eta_beta / S)
 * \endverbatim
 * Returns `0.0` if inputs are out of bounds, `eta` is null, or `S <= eps`.
 */
struct MultiPhaseSwitch {
  static constexpr double kDefaultEps = 1e-30;  ///< Default denominator guard.

  double eps{kDefaultEps};  ///< Threshold below which `sum_k eta_k^2` is treated as zero.

  /// \brief Default-construct with `kDefaultEps`.
  MultiPhaseSwitch() = default;

  /**
   * \brief Construct and validate a multi-phase switching function.
   * \param epsilon Non-negative finite denominator guard.
   * \throws std::invalid_argument If `epsilon` is negative or non-finite.
   */
  explicit MultiPhaseSwitch(double epsilon);

  /**
   * \brief Validate that `eps` is finite and non-negative.
   * \throws std::invalid_argument If `eps` is negative or non-finite.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Optional key: `eps` (default `kDefaultEps`).
   *
   * \param params Parameter container.
   * \return Validated `MultiPhaseSwitch`.
   * \throws std::invalid_argument If parameters are invalid.
   */
  static MultiPhaseSwitch fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `hAlpha(eta)`.
   * \param eta Pointer to array of `n` order parameters.
   * \param n Number of order parameters.
   * \param alpha Target phase index in `[0, n)`.
   * \return Switching weight `hAlpha`, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double eval(const double* eta, int n,
                                     int alpha) const noexcept {
    constexpr double kZero = 0.0;
    if (eta == nullptr || n <= 0 || alpha < 0 || alpha >= n) {
      return kZero;
    }
    double sum = kZero;
    for (int k = 0; k < n; ++k) {
      sum += eta[k] * eta[k];
    }
    if (sum <= eps) {
      return kZero;
    }
    const double ea = eta[alpha];
    return (ea * ea) / sum;
  }

  /**
   * \brief Evaluate partial derivative `dh_alpha / d(eta_beta)`.
   * \param eta Pointer to array of `n` order parameters.
   * \param n Number of order parameters.
   * \param alpha Target phase index in `[0, n)`.
   * \param beta Differentiation phase index in `[0, n)`.
   * \return Partial derivative value, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double deriv(const double* eta, int n, int alpha,
                                      int beta) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kTwo = 2.0;
    if (eta == nullptr || n <= 0 || alpha < 0 || alpha >= n || beta < 0 ||
        beta >= n) {
      return kZero;
    }
    double sum = kZero;
    for (int k = 0; k < n; ++k) {
      sum += eta[k] * eta[k];
    }
    if (sum <= eps) {
      return kZero;
    }
    const double ea = eta[alpha];
    const double eb = eta[beta];
    const double inv_s = 1.0 / sum;
    const double delta = (alpha == beta) ? 1.0 : kZero;
    return (kTwo * ea * inv_s) * (delta - ea * eb * inv_s);
  }
};

static_assert(std::is_trivially_copyable_v<MultiPhaseSwitch>,
              "MultiPhaseSwitch must be trivially copyable for device capture");

/// Supported scalar interpolation kinds for tagged POD dispatch.
enum class InterpolationKind : std::uint8_t {
  MoelansCubic,    ///< `h(phi) = phi^2 * (3 - 2 * phi)`.
  MoelansQuintic,  ///< `h(phi) = phi^3 * (10 - 15 * phi + 6 * phi^2)`.
  Linear,          ///< `h(phi) = phi`.
};

/**
 * \brief Parse an `InterpolationKind` from a string name.
 *
 * Accepts `"moelans_cubic"` / `"cubic"`, `"moelans_quintic"` / `"quintic"`,
 * and `"linear"`.
 *
 * \param name Case-sensitive interpolation name.
 * \return Matching `InterpolationKind`.
 * \throws std::invalid_argument If `name` is unrecognized.
 */
InterpolationKind parseInterpolationKind(const std::string& name);

/**
 * \brief Format an `InterpolationKind` as a canonical lowercase string.
 * \param kind Interpolation kind enum value.
 * \return Canonical name (`"moelans_cubic"`, `"moelans_quintic"`, or `"linear"`).
 * \throws std::invalid_argument If `kind` is unknown.
 */
std::string toString(InterpolationKind kind);

/**
 * \brief Trivially-copyable tagged scalar interpolation specification.
 *
 * Supports Host+Device evaluation without virtual dispatch or heap storage.
 */
struct InterpolationSpec {
  InterpolationKind kind{InterpolationKind::MoelansCubic};  ///< Active interpolation form.
  bool clamp_input{false};  ///< Whether to clamp `phi` to `[0, 1]`.

  /**
   * \brief Validate that `kind` holds a known enumerator.
   * \throws std::invalid_argument If `kind` is invalid.
   */
  void validate() const;

  /**
   * \brief Construct an `InterpolationSpec` from a `Parameters` container.
   *
   * Keys: `kind` (default `"moelans_cubic"`), `clamp_input` (default `false`).
   *
   * \param params Parameter container.
   * \return Validated `InterpolationSpec`.
   * \throws std::invalid_argument If any key has an invalid type or value.
   */
  static InterpolationSpec fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `h(phi)` for the active interpolation kind.
   * \param phi Phase-field value.
   * \return Interpolated value, or `0.0` for an invalid enumerator.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    switch (kind) {
      case InterpolationKind::MoelansCubic:
        return MoelansCubic{clamp_input}.eval(phi);
      case InterpolationKind::MoelansQuintic:
        return MoelansQuintic{clamp_input}.eval(phi);
      case InterpolationKind::Linear:
        return LinearInterpolation{clamp_input}.eval(phi);
    }
    return 0.0;
  }

  /**
   * \brief Evaluate `h'(phi)` for the active interpolation kind.
   * \param phi Phase-field value.
   * \return First derivative value, or `0.0` for an invalid enumerator.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi) const noexcept {
    switch (kind) {
      case InterpolationKind::MoelansCubic:
        return MoelansCubic{clamp_input}.deriv(phi);
      case InterpolationKind::MoelansQuintic:
        return MoelansQuintic{clamp_input}.deriv(phi);
      case InterpolationKind::Linear:
        return LinearInterpolation{clamp_input}.deriv(phi);
    }
    return 0.0;
  }

  /**
   * \brief Evaluate `h''(phi)` for the active interpolation kind.
   * \param phi Phase-field value.
   * \return Second derivative value, or `0.0` for an invalid enumerator.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double phi) const noexcept {
    switch (kind) {
      case InterpolationKind::MoelansCubic:
        return MoelansCubic{clamp_input}.deriv2(phi);
      case InterpolationKind::MoelansQuintic:
        return MoelansQuintic{clamp_input}.deriv2(phi);
      case InterpolationKind::Linear:
        return LinearInterpolation{clamp_input}.deriv2(phi);
    }
    return 0.0;
  }
};

/// Alias emphasizing polymorphic tagged-value usage of `InterpolationSpec`.
using InterpolationLaw = InterpolationSpec;

static_assert(std::is_trivially_copyable_v<InterpolationSpec>,
              "InterpolationSpec must be trivially copyable for device capture");

// =============================================================================
// 2. Potentials
// =============================================================================

/**
 * \brief Standard quartic double-well potential.
 * \verbatim
 *   g(phi)   = W * phi^2 * (1 - phi)^2
 *   g'(phi)  = 2 * W * phi * (1 - phi) * (1 - 2 * phi)
 *   g''(phi) = 2 * W * (1 - 6 * phi + 6 * phi^2)
 * \endverbatim
 */
struct DoubleWell {
  double W{1.0};  ///< Barrier height scale (must be finite and non-negative).

  /// \brief Default-construct with `W = 1.0`.
  DoubleWell() = default;

  /**
   * \brief Construct and validate a double-well potential.
   * \param barrier_height Finite, non-negative barrier height `W`.
   * \throws std::invalid_argument If `barrier_height` is negative or non-finite.
   */
  explicit DoubleWell(double barrier_height);

  /**
   * \brief Validate parameters (`W` finite and `>= 0`).
   * \throws std::invalid_argument If `W` is negative or non-finite.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `W` (required, finite and non-negative).
   *
   * \param params Parameter container.
   * \return Validated `DoubleWell`.
   * \throws std::invalid_argument If `W` is missing or invalid.
   */
  static DoubleWell fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `g(phi)`.
   * \param phi Phase-field value.
   * \return Potential energy density.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    constexpr double kOne = 1.0;
    const double one_m_p = kOne - phi;
    return W * phi * phi * one_m_p * one_m_p;
  }

  /**
   * \brief Evaluate `g'(phi)`.
   * \param phi Phase-field value.
   * \return First derivative with respect to `phi`.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi) const noexcept {
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    return kTwo * W * phi * (kOne - phi) * (kOne - kTwo * phi);
  }

  /**
   * \brief Evaluate `g''(phi)`.
   * \param phi Phase-field value.
   * \return Second derivative with respect to `phi`.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double phi) const noexcept {
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    constexpr double kSix = 6.0;
    return kTwo * W * (kOne - kSix * phi + kSix * phi * phi);
  }
};

static_assert(std::is_trivially_copyable_v<DoubleWell>,
              "DoubleWell must be trivially copyable for device capture");

/**
 * \brief Fixed-capacity Moelans multi-phase barrier potential (POD for device).
 * \verbatim
 *   B(eta) = m * [sum_i (eta_i^4 / 4 - eta_i^2 / 2)
 *                 + sum_{i < j} gamma_{ij} * eta_i^2 * eta_j^2 + 1/4]
 *   dB/d(eta_i)           = m * [eta_i^3 - eta_i
 *                                + 2 * eta_i * sum_{j != i} gamma_{ij} * eta_j^2]
 *   d^2B/d(eta_i)^2       = m * [3 * eta_i^2 - 1
 *                                + 2 * sum_{j != i} gamma_{ij} * eta_j^2]
 *   d^2B/d(eta_i)d(eta_j) = m * [4 * gamma_{ij} * eta_i * eta_j]   (i != j)
 * \endverbatim
 */
struct MultiPhaseBarrier {
  static constexpr int kMaxPhases = 8;  ///< Fixed maximum number of phases.

  double m{1.0};                         ///< Barrier scale factor (finite, `>= 0`).
  int n_phases{2};                       ///< Active phase count in `[1, kMaxPhases]`.
  double gamma[kMaxPhases][kMaxPhases]{};  ///< Symmetric zero-diagonal interaction matrix.

  /// \brief Default-construct with `m = 1.0`, `n_phases = 2`, zero `gamma`.
  MultiPhaseBarrier() = default;

  /**
   * \brief Construct with uniform off-diagonal interaction parameter `gamma`.
   * \param m_scale Finite non-negative barrier scale `m`.
   * \param num_phases Number of active phases in `[1, kMaxPhases]`.
   * \param uniform_gamma Finite off-diagonal interaction parameter.
   * \throws std::invalid_argument If any parameter is out of range or non-finite.
   */
  MultiPhaseBarrier(double m_scale, int num_phases, double uniform_gamma);

  /**
   * \brief Set symmetric interaction entry `gamma[i][j] = gamma[j][i] = value`.
   * \param i First phase index in `[0, n_phases)`.
   * \param j Second phase index in `[0, n_phases)`, must differ from `i`.
   * \param value Finite interaction coefficient.
   * \throws std::invalid_argument If indices are invalid, `i == j`, or `value` is non-finite.
   */
  void setGamma(int i, int j, double value);

  /**
   * \brief Validate barrier scale, phase count, and interaction matrix symmetry.
   * \throws std::invalid_argument If any invariant is violated.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys:
   * - `m`: finite non-negative scale (required).
   * - `n_phases`: integer in `[1, kMaxPhases]` (required unless inferred from
   *   matrix `gamma`).
   * - `gamma`: either a finite scalar (applied uniformly off-diagonal) or a
   *   square symmetric zero-diagonal `MatrixParam`.
   *
   * \param params Parameter container.
   * \return Validated `MultiPhaseBarrier`.
   * \throws std::invalid_argument If parameters are missing or invalid.
   */
  static MultiPhaseBarrier fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `B(eta)` over `n` order parameters.
   * \param eta Pointer to array of `n` order parameters.
   * \param n Number of order parameters (must satisfy `0 <= n <= kMaxPhases`).
   * \return Potential energy density, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double eval(const double* eta, int n) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kQuarter = 0.25;
    constexpr double kHalf = 0.5;
    if (eta == nullptr || n < 0 || n > kMaxPhases) {
      return kZero;
    }
    double self_sum = kZero;
    double pair_sum = kZero;
    for (int i = 0; i < n; ++i) {
      const double ei2 = eta[i] * eta[i];
      self_sum += kQuarter * ei2 * ei2 - kHalf * ei2;
      for (int j = i + 1; j < n; ++j) {
        const double ej2 = eta[j] * eta[j];
        pair_sum += gamma[i][j] * ei2 * ej2;
      }
    }
    return m * (self_sum + pair_sum + kQuarter);
  }

  /**
   * \brief Evaluate `B(eta)` using the configured `n_phases`.
   * \param eta Pointer to array of `n_phases` order parameters.
   * \return Potential energy density, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double eval(const double* eta) const noexcept {
    return eval(eta, n_phases);
  }

  /**
   * \brief Evaluate first partial derivative `dB / d(eta_i)`.
   * \param eta Pointer to array of `n` order parameters.
   * \param n Number of order parameters (must satisfy `0 <= n <= kMaxPhases`).
   * \param i Phase index in `[0, n)`.
   * \return Partial derivative value, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double deriv(const double* eta, int n,
                                      int i) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kTwo = 2.0;
    if (eta == nullptr || n < 0 || n > kMaxPhases || i < 0 || i >= n) {
      return kZero;
    }
    const double ei = eta[i];
    double cross = kZero;
    for (int j = 0; j < n; ++j) {
      if (j != i) {
        cross += gamma[i][j] * eta[j] * eta[j];
      }
    }
    return m * (ei * ei * ei - ei + kTwo * ei * cross);
  }

  /**
   * \brief Evaluate second partial derivative `d^2B / (d(eta_i) d(eta_j))`.
   * \param eta Pointer to array of `n` order parameters.
   * \param n Number of order parameters (must satisfy `0 <= n <= kMaxPhases`).
   * \param i First phase index in `[0, n)`.
   * \param j Second phase index in `[0, n)`.
   * \return Hessian entry, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(const double* eta, int n, int i,
                                       int j) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    constexpr double kThree = 3.0;
    constexpr double kFour = 4.0;
    if (eta == nullptr || n < 0 || n > kMaxPhases || i < 0 || i >= n ||
        j < 0 || j >= n) {
      return kZero;
    }
    if (i == j) {
      const double ei = eta[i];
      double cross = kZero;
      for (int k = 0; k < n; ++k) {
        if (k != i) {
          cross += gamma[i][k] * eta[k] * eta[k];
        }
      }
      return m * (kThree * ei * ei - kOne + kTwo * cross);
    }
    return m * (kFour * gamma[i][j] * eta[i] * eta[j]);
  }
};

static_assert(std::is_trivially_copyable_v<MultiPhaseBarrier>,
              "MultiPhaseBarrier must be trivially copyable for device capture");

/**
 * \brief Compact uniform-interaction Moelans multi-phase barrier potential.
 *
 * Evaluates the same polynomial family as `MultiPhaseBarrier` with a single
 * shared off-diagonal interaction parameter `gamma`, supporting arbitrary
 * active phase counts without an \verbatim O(kMaxPhases^2) \endverbatim matrix:
 * \verbatim
 *   B(eta) = m * [sum_i (eta_i^4/4 - eta_i^2/2)
 *                 + gamma * sum_{i < j} eta_i^2 * eta_j^2 + 1/4]
 * \endverbatim
 * Both `evalFromPack` and `derivFromPack` run in \verbatim O(n) \endverbatim
 * time directly over packed field pointers with zero per-cell buffer copies.
 */
struct UniformMultiPhaseBarrier {
  double m{1.0};      ///< Barrier scale factor (finite, `>= 0`).
  double gamma{1.5};  ///< Uniform off-diagonal interaction parameter (finite).
  int n_phases{2};    ///< Active phase count (`>= 1`).

  /// \brief Default-construct with `m = 1.0`, `gamma = 1.5`, `n_phases = 2`.
  UniformMultiPhaseBarrier() = default;

  /**
   * \brief Construct and validate a uniform multi-phase barrier.
   * \param m_scale       Finite non-negative barrier scale `m`.
   * \param num_phases    Active phase count (`>= 1`).
   * \param uniform_gamma Finite off-diagonal interaction parameter `gamma`.
   * \throws std::invalid_argument If any parameter is invalid or non-finite.
   */
  UniformMultiPhaseBarrier(double m_scale, int num_phases,
                           double uniform_gamma);

  /**
   * \brief Evaluate `B(eta)` directly from a packed array of field pointers.
   * \param ptrs  Array of read-only field slab pointers.
   * \param slots Canonical slot indices of the `n` participating fields.
   * \param n     Number of active phases (`>= 1`).
   * \param cell  Flattened local cell index.
   * \return Potential energy density at `cell`, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double evalFromPack(const double* const* ptrs,
                                             const int* slots, int n,
                                             std::size_t cell) const noexcept {
    if (ptrs == nullptr || slots == nullptr || n <= 0) {
      return 0.0;
    }
    double self_sum = 0.0;
    double pair_sum = 0.0;
    double running_e2 = 0.0;
    for (int i = 0; i < n; ++i) {
      const double ei = ptrs[slots[i]][cell];
      const double ei2 = ei * ei;
      self_sum += 0.25 * ei2 * ei2 - 0.5 * ei2;
      pair_sum += running_e2 * ei2;
      running_e2 += ei2;
    }
    return m * (self_sum + gamma * pair_sum + 0.25);
  }

  /**
   * \brief Evaluate the derivative from a target value and cross-phase sum.
   * \param ei    Target order-parameter value.
   * \param cross Precomputed \verbatim sum_{j != i} eta_j^2 \endverbatim.
   * \return Partial derivative value.
   */
  KOKKOS_INLINE_FUNCTION double derivFromCross(double ei,
                                                double cross) const noexcept {
    return m * (ei * ei * ei - ei + 2.0 * gamma * ei * cross);
  }

  /**
   * \brief Evaluate `dB / d(eta_i)` directly from a packed array of pointers.
   * \param ptrs  Array of read-only field slab pointers.
   * \param slots Canonical slot indices of the `n` participating fields.
   * \param n     Number of active phases (`>= 1`).
   * \param cell  Flattened local cell index.
   * \param i     Phase index in `[0, n)`.
   * \return Partial derivative value at `cell`, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double derivFromPack(const double* const* ptrs,
                                              const int* slots, int n,
                                              std::size_t cell,
                                              int i) const noexcept {
    if (ptrs == nullptr || slots == nullptr || n <= 0 || i < 0 || i >= n) {
      return 0.0;
    }
    const double ei = ptrs[slots[i]][cell];
    double cross = 0.0;
    for (int j = 0; j < n; ++j) {
      if (j != i) {
        const double ej = ptrs[slots[j]][cell];
        cross += ej * ej;
      }
    }
    return derivFromCross(ei, cross);
  }

  /**
   * \brief Evaluate `dB / d(eta_i)` using a precomputed sum of squares.
   *
   * Uses the direct packed derivative when the subtraction is ill-conditioned
   * or the staged sum is non-finite, preserving NaN propagation.
   *
   * \param ptrs   Array of read-only field slab pointers.
   * \param slots  Canonical slot indices of the `n` participating fields.
   * \param n      Number of active phases (`>= 1`).
   * \param cell   Flattened local cell index.
   * \param i      Phase index in `[0, n)`.
   * \param sum_e2 Precomputed \verbatim sum_{j=0}^{n-1} eta_j^2 \endverbatim at the cell.
   * \return Partial derivative value at `cell`, or `0.0` when guarded.
   */
  KOKKOS_INLINE_FUNCTION double derivWithSum(
      const double* const* ptrs, const int* slots, int n, std::size_t cell,
      int i, double sum_e2) const noexcept {
    if (ptrs == nullptr || slots == nullptr || n <= 0 || i < 0 || i >= n) {
      return 0.0;
    }
    const double ei = ptrs[slots[i]][cell];
    const double ei2 = ei * ei;
    const double cross = sum_e2 - ei2;
    const double scale = sum_e2 > ei2 ? sum_e2 : ei2;
    constexpr double kCancellationFactor = 32.0;
    const double cancellation_bound =
        kCancellationFactor * DBL_EPSILON * static_cast<double>(n) * scale;
    if (Kokkos::isfinite(ei) && Kokkos::isfinite(sum_e2) &&
        Kokkos::isfinite(cross) && cross >= 0.0 &&
        (cross > cancellation_bound || scale == 0.0)) {
      return derivFromCross(ei, cross);
    }
    return derivFromPack(ptrs, slots, n, cell, i);
  }
};

static_assert(std::is_trivially_copyable_v<UniformMultiPhaseBarrier>,
              "UniformMultiPhaseBarrier must be trivially copyable for device capture");

/**
 * \brief Binary regular-solution mixing free energy with safe log clamping.
 * \verbatim
 *   f(c)   = a * c * (1 - c) + R * T * [c * log(c) + (1 - c) * log(1 - c)]
 *   f'(c)  = a * (1 - 2 * c) + R * T * log(c / (1 - c))
 *   f''(c) = -2 * a + R * T / (c * (1 - c))
 * \endverbatim
 * Concentration `c` is clamped to `[eps, 1 - eps]` prior to evaluation.
 */
struct RegularSolution {
  static constexpr double kGasConstant = 8.314462618;  ///< Default molar gas constant [J/(mol K)].
  static constexpr double kDefaultEps = 1e-12;         ///< Default concentration clamp margin.

  double a{0.0};            ///< Regular-solution interaction parameter (finite).
  double R{kGasConstant};   ///< Gas constant (finite and `> 0`).
  double T{1.0};            ///< Absolute temperature (finite and `> 0`).
  double eps{kDefaultEps};  ///< Safe log clamp margin in `(0, 0.5)`.

  /// \brief Default-construct with `a = 0`, `R = kGasConstant`, `T = 1`, `eps = kDefaultEps`.
  RegularSolution() = default;

  /**
   * \brief Construct and validate a regular-solution potential.
   * \param interaction Interaction parameter `a` (finite).
   * \param gas_constant Positive finite gas constant `R`.
   * \param temperature Positive finite temperature `T`.
   * \param clamp_eps Safe log margin `eps` in `(0, 0.5)`.
   * \throws std::invalid_argument If any parameter is invalid or non-finite.
   */
  RegularSolution(double interaction, double gas_constant, double temperature,
                  double clamp_eps = kDefaultEps);

  /**
   * \brief Validate all parameters.
   * \throws std::invalid_argument If any parameter is out of range or non-finite.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `a` (default `0.0`), `R` (default `kGasConstant`), `T` (required,
   * positive), `eps` (default `kDefaultEps`).
   *
   * \param params Parameter container.
   * \return Validated `RegularSolution`.
   * \throws std::invalid_argument If parameters are missing or invalid.
   */
  static RegularSolution fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `f(c)` with clamped concentration.
   * \param c Mole fraction / concentration.
   * \return Free energy density.
   */
  KOKKOS_INLINE_FUNCTION double eval(double c) const noexcept {
    constexpr double kOne = 1.0;
    const double cs = detail::clampRange(c, eps, kOne - eps);
    const double omc = kOne - cs;
    return a * cs * omc + R * T * (cs * Kokkos::log(cs) + omc * Kokkos::log(omc));
  }

  /**
   * \brief Evaluate `f'(c)` with clamped concentration.
   * \param c Mole fraction / concentration.
   * \return First derivative (chemical potential).
   */
  KOKKOS_INLINE_FUNCTION double deriv(double c) const noexcept {
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    const double cs = detail::clampRange(c, eps, kOne - eps);
    const double omc = kOne - cs;
    return a * (kOne - kTwo * cs) + R * T * Kokkos::log(cs / omc);
  }

  /**
   * \brief Evaluate `f''(c)` with clamped concentration.
   * \param c Mole fraction / concentration.
   * \return Second derivative (thermodynamic factor).
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double c) const noexcept {
    constexpr double kOne = 1.0;
    constexpr double kTwo = 2.0;
    const double cs = detail::clampRange(c, eps, kOne - eps);
    return -kTwo * a + (R * T) / (cs * (kOne - cs));
  }
};

static_assert(std::is_trivially_copyable_v<RegularSolution>,
              "RegularSolution must be trivially copyable for device capture");

/**
 * \brief Parabolic single-phase free energy and its Legendre transform.
 * \verbatim
 *   f(c)          = 0.5 * (c - c_eq)^2 / chi + K
 *   f'(c)         = (c - c_eq) / chi
 *   f''(c)        = 1 / chi
 *   cOfMu(mu)   = c_eq + chi * mu
 *   omegaOfMu   = -0.5 * chi * mu^2 - c_eq * mu + K
 * \endverbatim
 */
struct ParabolicPhase {
  double c_eq{0.0};  ///< Equilibrium composition (finite).
  double chi{1.0};   ///< Susceptibility `1 / f''` (finite and `> 0`).
  double K{0.0};     ///< Energy offset (finite).

  /// \brief Default-construct with `c_eq = 0`, `chi = 1`, `K = 0`.
  ParabolicPhase() = default;

  /**
   * \brief Construct and validate a parabolic phase potential.
   * \param equilibrium_c Finite equilibrium composition `c_eq`.
   * \param susceptibility Strictly positive finite susceptibility `chi`.
   * \param offset Finite energy offset `K`.
   * \throws std::invalid_argument If `chi <= 0` or any parameter is non-finite.
   */
  ParabolicPhase(double equilibrium_c, double susceptibility,
                 double offset = 0.0);

  /**
   * \brief Validate parameters (`chi > 0`, all finite).
   * \throws std::invalid_argument If any invariant is violated.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `c_eq` (required), `chi` (required, strictly positive), `K` (default
   * `0.0`).
   *
   * \param params Parameter container.
   * \return Validated `ParabolicPhase`.
   * \throws std::invalid_argument If parameters are missing or invalid.
   */
  static ParabolicPhase fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `f(c)`.
   * \param c Composition.
   * \return Free energy density, or `0.0` if `chi <= 0`.
   */
  KOKKOS_INLINE_FUNCTION double eval(double c) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kHalf = 0.5;
    if (chi <= kZero) {
      return kZero;
    }
    const double dc = c - c_eq;
    return kHalf * (dc * dc) / chi + K;
  }

  /**
   * \brief Evaluate chemical potential `f'(c)`.
   * \param c Composition.
   * \return First derivative `(c - c_eq) / chi`, or `0.0` if `chi <= 0`.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double c) const noexcept {
    constexpr double kZero = 0.0;
    if (chi <= kZero) {
      return kZero;
    }
    return (c - c_eq) / chi;
  }

  /**
   * \brief Evaluate curvature `f''(c)`.
   * \param c Composition (unused; curvature is constant).
   * \return Second derivative `1 / chi`, or `0.0` if `chi <= 0`.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double c) const noexcept {
    (void)c;
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    if (chi <= kZero) {
      return kZero;
    }
    return kOne / chi;
  }

  /**
   * \brief Recover phase composition from chemical potential `mu`.
   * \param mu Chemical potential.
   * \return Composition `c_eq + chi * mu`.
   */
  KOKKOS_INLINE_FUNCTION double cOfMu(double mu) const noexcept {
    return c_eq + chi * mu;
  }

  /**
   * \brief Evaluate grand potential `omega(mu) = f(c(mu)) - mu * c(mu)`.
   * \param mu Chemical potential.
   * \return Grand potential density `-0.5 * chi * mu^2 - c_eq * mu + K`.
   */
  KOKKOS_INLINE_FUNCTION double omegaOfMu(double mu) const noexcept {
    constexpr double kHalf = 0.5;
    return -kHalf * chi * mu * mu - c_eq * mu + K;
  }
};

static_assert(std::is_trivially_copyable_v<ParabolicPhase>,
              "ParabolicPhase must be trivially copyable for device capture");

/**
 * \brief Clausius-Clapeyron thermal coupling free energy.
 * \verbatim
 *   f(phi, T) = (S_L / T_m) * (T - T_m) * h(phi)
 *               - (cp / (2 * T_m)) * (T - T_m)^2
 *   H(phi, T) = cp * T - S_L * h(phi)
 * \endverbatim
 */
struct ClausiusClapeyron {
  double S_L{1.0};            ///< Latent enthalpy scale factor (finite).
  double T_m{1.0};            ///< Melting temperature (finite and `> 0`).
  double cp{1.0};             ///< Specific heat capacity (finite and `> 0`).
  InterpolationSpec interp{};  ///< Interpolation function `h(phi)`.

  /// \brief Default-construct with unit parameters and `MoelansCubic`.
  ClausiusClapeyron() = default;

  /**
   * \brief Construct and validate a Clausius-Clapeyron potential.
   * \param latent_scale Finite latent enthalpy scale `S_L`.
   * \param melting_temp Strictly positive finite melting temperature `T_m`.
   * \param heat_capacity Strictly positive finite heat capacity `cp`.
   * \param interpolation Interpolation specification `h(phi)`.
   * \throws std::invalid_argument If `T_m <= 0`, `cp <= 0`, or any value is invalid.
   */
  ClausiusClapeyron(double latent_scale, double melting_temp,
                    double heat_capacity,
                    InterpolationSpec interpolation = {});

  /**
   * \brief Validate parameters (`T_m > 0`, `cp > 0`, `S_L` finite, valid `interp`).
   * \throws std::invalid_argument If any invariant is violated.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `S_L` (required, finite), `T_m` (required, positive), `cp`
   * (required, positive), optional nested `interp` (`Parameters`) or
   * `interp_kind` (`std::string`) and `clamp_input` (`bool`).
   *
   * \param params Parameter container.
   * \return Validated `ClausiusClapeyron`.
   * \throws std::invalid_argument If parameters are missing or invalid.
   */
  static ClausiusClapeyron fromParameters(const Parameters& params);

  /**
   * \brief Evaluate `f(phi, T)`.
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Thermal free-energy contribution, or `0.0` if `T_m <= 0`.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi, double T) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kHalf = 0.5;
    if (T_m <= kZero) {
      return kZero;
    }
    const double dT = T - T_m;
    return (S_L / T_m) * dT * interp.eval(phi) - (kHalf * cp / T_m) * dT * dT;
  }

  /**
   * \brief Evaluate `df / dphi` at fixed `T` (alias for `derivPhi`).
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Partial derivative `df/dphi|_T`.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi, double T) const noexcept {
    return derivPhi(phi, T);
  }

  /**
   * \brief Evaluate `d^2f / dphi^2` at fixed `T` (alias for `deriv2Phi`).
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Second partial derivative `d^2f/dphi^2|_T`.
   */
  KOKKOS_INLINE_FUNCTION double deriv2(double phi, double T) const noexcept {
    return deriv2Phi(phi, T);
  }

  /**
   * \brief Evaluate `df / dphi` at fixed `T`.
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Partial derivative `(S_L / T_m) * (T - T_m) * h'(phi)`.
   */
  KOKKOS_INLINE_FUNCTION double derivPhi(double phi, double T) const noexcept {
    constexpr double kZero = 0.0;
    if (T_m <= kZero) {
      return kZero;
    }
    return (S_L / T_m) * (T - T_m) * interp.deriv(phi);
  }

  /**
   * \brief Evaluate `d^2f / dphi^2` at fixed `T`.
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Second partial derivative `(S_L / T_m) * (T - T_m) * h''(phi)`.
   */
  KOKKOS_INLINE_FUNCTION double deriv2Phi(double phi,
                                           double T) const noexcept {
    constexpr double kZero = 0.0;
    if (T_m <= kZero) {
      return kZero;
    }
    return (S_L / T_m) * (T - T_m) * interp.deriv2(phi);
  }

  /**
   * \brief Evaluate `df / dT` at fixed `phi`.
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Partial derivative `(S_L / T_m) * h(phi) - (cp / T_m) * (T - T_m)`.
   */
  KOKKOS_INLINE_FUNCTION double derivT(double phi, double T) const noexcept {
    constexpr double kZero = 0.0;
    if (T_m <= kZero) {
      return kZero;
    }
    return (S_L / T_m) * interp.eval(phi) - (cp / T_m) * (T - T_m);
  }

  /**
   * \brief Evaluate `d^2f / dT^2` at fixed `phi`.
   * \param phi Phase-field value (unused).
   * \param T Temperature (unused).
   * \return Second partial derivative `-cp / T_m`, or `0.0` if `T_m <= 0`.
   */
  KOKKOS_INLINE_FUNCTION double deriv2T(double phi, double T) const noexcept {
    (void)phi;
    (void)T;
    constexpr double kZero = 0.0;
    if (T_m <= kZero) {
      return kZero;
    }
    return -cp / T_m;
  }

  /**
   * \brief Evaluate mixed partial derivative `d^2f / (dphi dT)`.
   * \param phi Phase-field value.
   * \param T Temperature (unused).
   * \return Mixed derivative `(S_L / T_m) * h'(phi)`, or `0.0` if `T_m <= 0`.
   */
  KOKKOS_INLINE_FUNCTION double derivPhiT(double phi,
                                            double T) const noexcept {
    (void)T;
    constexpr double kZero = 0.0;
    if (T_m <= kZero) {
      return kZero;
    }
    return (S_L / T_m) * interp.deriv(phi);
  }

  /**
   * \brief Evaluate enthalpy `H(phi, T) = cp * T - S_L * h(phi)`.
   * \param phi Phase-field value.
   * \param T Temperature.
   * \return Enthalpy density.
   */
  KOKKOS_INLINE_FUNCTION double enthalpy(double phi, double T) const noexcept {
    return cp * T - S_L * interp.eval(phi);
  }
};

static_assert(std::is_trivially_copyable_v<ClausiusClapeyron>,
              "ClausiusClapeyron must be trivially copyable for device capture");

// =============================================================================
// 3. Properties & Mixtures
// =============================================================================

/**
 * \brief Constant scalar material property independent of phase.
 */
struct ConstantProperty {
  double value{0.0};  ///< Constant property value (finite).

  /// \brief Default-construct with `value = 0.0`.
  ConstantProperty() = default;

  /**
   * \brief Construct and validate a constant property.
   * \param constant_value Finite property value.
   * \throws std::invalid_argument If `constant_value` is non-finite.
   */
  explicit ConstantProperty(double constant_value);

  /**
   * \brief Validate that `value` is finite.
   * \throws std::invalid_argument If `value` is non-finite.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `value` (required, finite).
   *
   * \param params Parameter container.
   * \return Validated `ConstantProperty`.
   * \throws std::invalid_argument If `value` is missing or non-finite.
   */
  static ConstantProperty fromParameters(const Parameters& params);

  /**
   * \brief Evaluate the constant property.
   * \param phi Phase-field value (unused).
   * \return Stored constant `value`.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi = 0.0) const noexcept {
    (void)phi;
    return value;
  }

  /**
   * \brief Evaluate the derivative with respect to `phi`.
   * \param phi Phase-field value (unused).
   * \return Always `0.0`.
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi = 0.0) const noexcept {
    (void)phi;
    return 0.0;
  }
};

static_assert(std::is_trivially_copyable_v<ConstantProperty>,
              "ConstantProperty must be trivially copyable for device capture");

/// Two-phase mixture rules supported by `InterpolatedProperty`.
enum class MixtureRule : std::uint8_t {
  Voigt,           ///< Arithmetic rule: `(1 - p) * val_a + p * val_b`.
  Reuss,           ///< Harmonic rule: `1 / ((1 - p) / val_a + p / val_b)`.
  MoelansCubic,    ///< Cubic Moelans switch between `val_a` and `val_b`.
  MoelansQuintic,  ///< Quintic Moelans switch between `val_a` and `val_b`.
  Threshold,       ///< Step rule: `phi >= threshold ? val_b : val_a`.
};

/**
 * \brief Parse a `MixtureRule` from a string name.
 *
 * Accepts `"voigt"`, `"reuss"`, `"moelans_cubic"` / `"cubic"`,
 * `"moelans_quintic"` / `"quintic"`, and `"threshold"`.
 *
 * \param name Case-sensitive mixture rule name.
 * \return Matching `MixtureRule`.
 * \throws std::invalid_argument If `name` is unrecognized.
 */
MixtureRule parseMixtureRule(const std::string& name);

/**
 * \brief Format a `MixtureRule` as a canonical lowercase string.
 * \param rule Mixture rule enum value.
 * \return Canonical name string.
 * \throws std::invalid_argument If `rule` is unknown.
 */
std::string toString(MixtureRule rule);

/**
 * \brief Two-phase interpolated material property over phase variable `phi`.
 *
 * Maps `phi = 0 -> val_a` and `phi = 1 -> val_b` using the selected
 * `MixtureRule`.
 */
struct InterpolatedProperty {
  MixtureRule rule{MixtureRule::MoelansCubic};  ///< Active mixture rule.
  double val_a{0.0};        ///< Property value at `phi = 0`.
  double val_b{1.0};        ///< Property value at `phi = 1`.
  double threshold{0.5};    ///< Cutoff used by `MixtureRule::Threshold`.
  bool clamp_input{true};   ///< Whether to clamp `phi` to `[0, 1]`.

  /// \brief Default-construct with `MoelansCubic`, `val_a = 0`, `val_b = 1`.
  InterpolatedProperty() = default;

  /**
   * \brief Construct and validate an interpolated property.
   * \param mix_rule Two-phase mixture rule.
   * \param a Property value at `phi = 0`.
   * \param b Property value at `phi = 1`.
   * \param thresh Cutoff for `MixtureRule::Threshold` (default `0.5`).
   * \param clamp Whether to clamp `phi` to `[0, 1]` (default `true`).
   * \throws std::invalid_argument If values are non-finite, `mix_rule` is
   *         invalid, or `mix_rule == MixtureRule::Reuss` with `a <= 0` or `b <= 0`.
   */
  InterpolatedProperty(MixtureRule mix_rule, double a, double b,
                       double thresh = 0.5, bool clamp = true);

  /**
   * \brief Validate rule and parameter values.
   * \throws std::invalid_argument If any invariant is violated.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `rule` (default `"moelans_cubic"`), `val_a` (required), `val_b`
   * (required), `threshold` (default `0.5`), `clamp_input` (default `true`).
   *
   * \param params Parameter container.
   * \return Validated `InterpolatedProperty`.
   * \throws std::invalid_argument If parameters are missing or invalid.
   */
  static InterpolatedProperty fromParameters(const Parameters& params);

  /**
   * \brief Evaluate the mixed property at phase value `phi`.
   * \param phi Phase-field value.
   * \return Mixed property value, or `0.0` when guarded (e.g. zero Reuss denominator).
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    switch (rule) {
      case MixtureRule::Voigt: {
        const double p = clamp_input ? detail::clampUnit(phi) : phi;
        return (kOne - p) * val_a + p * val_b;
      }
      case MixtureRule::Reuss: {
        if (val_a == kZero || val_b == kZero) {
          return kZero;
        }
        const double p = clamp_input ? detail::clampUnit(phi) : phi;
        const double denom = (kOne - p) / val_a + p / val_b;
        return (denom == kZero) ? kZero : (kOne / denom);
      }
      case MixtureRule::MoelansCubic: {
        const double h = MoelansCubic{clamp_input}.eval(phi);
        return (kOne - h) * val_a + h * val_b;
      }
      case MixtureRule::MoelansQuintic: {
        const double h = MoelansQuintic{clamp_input}.eval(phi);
        return (kOne - h) * val_a + h * val_b;
      }
      case MixtureRule::Threshold:
        return (phi >= threshold) ? val_b : val_a;
    }
    return kZero;
  }

  /**
   * \brief Evaluate the derivative of the mixed property with respect to `phi`.
   * \param phi Phase-field value.
   * \return Derivative value (`0.0` for `Threshold` or clamped exterior).
   */
  KOKKOS_INLINE_FUNCTION double deriv(double phi) const noexcept {
    constexpr double kZero = 0.0;
    constexpr double kOne = 1.0;
    switch (rule) {
      case MixtureRule::Voigt:
        if (clamp_input && (phi < kZero || phi > kOne)) {
          return kZero;
        }
        return val_b - val_a;
      case MixtureRule::Reuss: {
        if ((clamp_input && (phi < kZero || phi > kOne)) || val_a == kZero ||
            val_b == kZero) {
          return kZero;
        }
        const double denom = (kOne - phi) / val_a + phi / val_b;
        if (denom == kZero) {
          return kZero;
        }
        return (val_b - val_a) / (val_a * val_b * denom * denom);
      }
      case MixtureRule::MoelansCubic:
        return MoelansCubic{clamp_input}.deriv(phi) * (val_b - val_a);
      case MixtureRule::MoelansQuintic:
        return MoelansQuintic{clamp_input}.deriv(phi) * (val_b - val_a);
      case MixtureRule::Threshold:
        return kZero;
    }
    return kZero;
  }
};

static_assert(
    std::is_trivially_copyable_v<InterpolatedProperty>,
    "InterpolatedProperty must be trivially copyable for device capture");

/**
 * \brief Trivially-copyable runtime formula property backed by `CompiledExpr`.
 *
 * Host construction compiles or copies a `ScalarExpr` into the fixed-size
 * `CompiledExpr` bytecode program so the property can be captured by value in
 * Kokkos Host and CUDA kernels.
 */
struct ExprProperty {
  CompiledExpr program{};  ///< Compiled stack-VM bytecode program.

  /// \brief Default-construct an empty expression property.
  ExprProperty() = default;

  /**
   * \brief Construct and validate from a compiled `ScalarExpr`.
   * \param expr Compiled scalar expression.
   * \throws std::invalid_argument If `expr` is empty or exceeds bytecode limits.
   */
  explicit ExprProperty(const ScalarExpr& expr);

  /**
   * \brief Construct and validate from a raw `CompiledExpr`.
   * \param compiled_program Compiled stack-VM bytecode.
   * \throws std::invalid_argument If program metadata is empty or out of bounds.
   */
  explicit ExprProperty(const CompiledExpr& compiled_program);

  /**
   * \brief Compile a formula string into an `ExprProperty`.
   * \param formula Algebraic formula expression.
   * \param var_names Ordered variable names (default `{"phi"}`).
   * \return Validated `ExprProperty`.
   * \throws std::invalid_argument If compilation fails.
   */
  static ExprProperty compile(
      const std::string& formula,
      const std::vector<std::string>& var_names = {"phi"});

  /**
   * \brief Validate that the bytecode program metadata is non-empty and in bounds.
   * \throws std::invalid_argument If `program` is uninitialized or malformed.
   */
  void validate() const;

  /**
   * \brief Construct from a `Parameters` container.
   *
   * Keys: `formula` (`std::string`, required), `variables`
   * (`std::vector<std::string>`, optional, default `{"phi"}`).
   *
   * \param params Parameter container.
   * \return Validated `ExprProperty`.
   * \throws std::invalid_argument If parameters are missing or compilation fails.
   */
  static ExprProperty fromParameters(const Parameters& params);

  /**
   * \brief Evaluate a 0- or 1-variable expression at `phi`.
   * \param phi Input value bound to variable slot 0 (ignored when `n_vars == 0`).
   * \return Evaluated scalar result, or `0.0` if `n_vars > 1` or VM guard triggers.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    if (program.n_vars == 0) {
      return program.eval(nullptr);
    }
    if (program.n_vars == 1) {
      const double vars[1] = {phi};
      return program.eval(vars);
    }
    return 0.0;
  }

  /**
   * \brief Evaluate a multi-variable expression on an array of variable values.
   * \param vars Pointer to at least `program.n_vars` values.
   * \return Evaluated scalar result, or `0.0` if VM guards fail.
   */
  KOKKOS_INLINE_FUNCTION double evalVars(const double* vars) const noexcept {
    return program.eval(vars);
  }
};

static_assert(std::is_trivially_copyable_v<ExprProperty>,
              "ExprProperty must be trivially copyable for device capture");

/// Active alternative inside `PropertyLaw`.
enum class PropertyKind : std::uint8_t {
  Constant,      ///< `ConstantProperty`.
  Interpolated,  ///< `InterpolatedProperty`.
  Expr,          ///< `ExprProperty`.
};

/**
 * \brief Trivially-copyable tagged wrapper unifying all material property laws.
 *
 * Captures cleanly by value in Host and CUDA Kokkos kernels without virtual
 * dispatch or heap allocations.
 */
struct PropertyLaw {
  PropertyKind kind{PropertyKind::Constant};  ///< Active property variant.
  ConstantProperty constant{};                ///< Payload when `kind == Constant`.
  InterpolatedProperty interpolated{};        ///< Payload when `kind == Interpolated`.
  ExprProperty expr{};                        ///< Payload when `kind == Expr`.

  /// \brief Default-construct as a zero `ConstantProperty`.
  PropertyLaw() = default;

  /**
   * \brief Wrap a `ConstantProperty`.
   * \param prop Constant property payload.
   */
  PropertyLaw(ConstantProperty prop) noexcept  // NOLINT(google-explicit-constructor)
      : kind(PropertyKind::Constant), constant(prop) {}

  /**
   * \brief Wrap an `InterpolatedProperty`.
   * \param prop Interpolated property payload.
   */
  PropertyLaw(InterpolatedProperty prop) noexcept  // NOLINT(google-explicit-constructor)
      : kind(PropertyKind::Interpolated), interpolated(prop) {}

  /**
   * \brief Wrap an `ExprProperty`.
   * \param prop Expression property payload.
   */
  PropertyLaw(ExprProperty prop) noexcept  // NOLINT(google-explicit-constructor)
      : kind(PropertyKind::Expr), expr(prop) {}

  /**
   * \brief Validate the active property payload.
   * \throws std::invalid_argument If `kind` is invalid or the payload fails validation.
   */
  void validate() const;

  /**
   * \brief Construct a `PropertyLaw` from a `Parameters` container.
   *
   * Dispatches on key `kind` (`"constant"`, `"interpolated"`, or `"expr"`).
   *
   * \param params Parameter container.
   * \return Validated `PropertyLaw`.
   * \throws std::invalid_argument If `kind` is missing, unknown, or payload parameters are invalid.
   */
  static PropertyLaw fromParameters(const Parameters& params);

  /**
   * \brief Evaluate the active property law at phase value `phi`.
   * \param phi Phase-field value.
   * \return Property value, or `0.0` if `kind` is invalid or guarded.
   */
  KOKKOS_INLINE_FUNCTION double eval(double phi) const noexcept {
    switch (kind) {
      case PropertyKind::Constant:
        return constant.eval(phi);
      case PropertyKind::Interpolated:
        return interpolated.eval(phi);
      case PropertyKind::Expr:
        return expr.eval(phi);
    }
    return 0.0;
  }
};

static_assert(std::is_trivially_copyable_v<PropertyLaw>,
              "PropertyLaw must be trivially copyable for device capture");

// =============================================================================
// 4. Host+Device Batch Evaluation Helpers
// =============================================================================

/**
 * \brief Evaluate a `PropertyLaw` pointwise on `phi` into `out` (Host or Device).
 *
 * Dispatches on `phi.residency()` using Kokkos without extra host/device
 * transfers. Both fields must share identical local shape and residency.
 * In-place evaluation (`&phi == &out`) is supported.
 *
 * \param law Validated property law (if `Expr`, must have at most 1 variable).
 * \param phi Input phase field.
 * \param out Output property field (overwritten).
 * \throws std::invalid_argument If `law` is invalid, requires `> 1` variables,
 *         or if `phi` and `out` differ in shape or residency.
 * \throws std::logic_error If either field is moved-from or has a conflicting lease.
 */
void evaluateProperty(const PropertyLaw& law, const Field<double>& phi,
                       Field<double>& out);

/**
 * \brief Evaluate an `InterpolationSpec` pointwise on `phi` into `out`.
 * \param interp Interpolation specification.
 * \param phi Input phase field.
 * \param out Output field holding `h(phi)`.
 * \throws std::invalid_argument If `interp` is invalid or shapes/residencies differ.
 * \throws std::logic_error If either field is moved-from or has a conflicting lease.
 */
void evaluateInterpolation(const InterpolationSpec& interp,
                            const Field<double>& phi, Field<double>& out);

/**
 * \brief Evaluate `InterpolationSpec::deriv` pointwise on `phi` into `out`.
 * \param interp Interpolation specification.
 * \param phi Input phase field.
 * \param out Output field holding `h'(phi)`.
 * \throws std::invalid_argument If `interp` is invalid or shapes/residencies differ.
 * \throws std::logic_error If either field is moved-from or has a conflicting lease.
 */
void evaluateInterpolationDeriv(const InterpolationSpec& interp,
                                  const Field<double>& phi, Field<double>& out);

}  // namespace alouette
