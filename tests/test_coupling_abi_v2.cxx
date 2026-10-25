// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_coupling_abi_v2.cxx
 * \brief The ABI v2 gate: the case matrix, the law/interval refusals, the
 *        transactional macro-state contract, the micro-clock readback and the
 *        M6 property query (the anti-mirror pin).
 * \author Tommaso Barani
 *
 * WHY THIS GATE EXISTS. `alouette-micro/2` (docs/DESIGN_SLOTH_COUPLING_
 * TEMPERATURE.md sections 2.1, 3 and 4) adds a case selector, a set of law
 * fields, two exports and a case-gated macro-state contract. Every one of them
 * is a place where a plausible-looking wrong answer can hide:
 *
 * 1. THE SELECTOR IS REFUSED WHEN UNSET. A zero-initialized configuration is
 *    invalid (there is no implicit T0), and the temperature cases are refused
 *    on the thermal kind and on every model other than `spinodal_ch`. The
 *    message must name the selector, because a caller reading it has to know
 *    which integer to set.
 *
 * 2. THE WHOLE DECLARED LAW INTERVAL IS VALIDATED AT CREATE. The laws are
 *    smooth exponentials, so the endpoints bound the interval; a parameter set
 *    that only fails part-way through a macro run would be a refusal far too
 *    late. Each refusal is checked for its CODE and a distinguishing substring,
 *    and (case 4 onward) for the TRANSACTIONAL property: a refused call must
 *    leave the handle usable.
 *
 * 3. THE TAIL OF `set_macro_state` IS CASE-GATED. T0 keeps the v1 non-zero
 *    temperature refusal (ESTATE, "non-zero macro temperature"); the
 *    temperature cases accept an INCLUDING interval and refuse everything else;
 *    T-feedback additionally refuses an underflowed effective increment and a
 *    resource-cap violation HERE, before any mutation, with a request for a
 *    smaller macro step.
 *
 * 4. THE TAU READBACK IS THE ACTUAL SOLVER CLOCK. It is compared with an
 *    INDEPENDENT transcription of the clock law, and it must reset on
 *    set_microstructure: a commanded accumulation would pass a T0-only test and
 *    fail the moment r(T) varies.
 *
 * 5. THE ANTI-MIRROR PIN. The property query's field is compared BYTE FOR BYTE
 *    (memcmp) with a DIRECT in-test `PhaseFieldMap` + `compute` +
 *    `scalar_property` call. The test links `alouette_core`, so it calls M6
 *    itself: the pin is that the ABI went THROUGH M6, not around it. A
 *    re-implemented lever rule or a raw [0, 1] reading of the field is this
 *    repository's most expensive historical bug class (the M3 kernels), and a
 *    scaling-only check cannot catch it. The byte pin runs at T = T_ref, where
 *    both laws are exactly their reference values (exp(0) = 1), so the
 *    comparison pins the MAP rather than the exponential's last bit; the
 *    second query at a different in-interval temperature pins the rescaling,
 *    which is the half the ABI owns.
 *
 * The gate is serial (the S0 handles are one rank per process), so it runs
 * without mpirun; the multi-rank aspects belong to
 * test_coupling_abi_guard_pairing.cxx.
 */
#include "alouette/coupling/alouette_micro.h"

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "gold.h"

namespace {

using alouette::Field;
using alouette::SpectralGrid;
using alouette::homogenization::composite::InterfaceGeometry;
using alouette::homogenization::composite::PhaseFieldMap;
using alouette::homogenization::composite::ScalarMap;

/// Checks failed so far; the exit code.
int g_failures = 0;

/// The micro cell's edge, in voxels.
constexpr int kN = 16;
/// 2 pi (strict C++20 has no M_PI).
constexpr double kTwoPi = 6.283185307179586476925286766559;

// The synthetic law fixture of design section 3: T_ref = 600 K, the declared
// interval [500, 700] K, lambda refs 2 and 40 W/(m K), b_1 = 0.5, b_2 = 1 and
// A = 2400 K. SYNTHETIC test parameters, not measured properties.
constexpr double kLambda1Ref = 2.0;
constexpr double kLambda2Ref = 40.0;
constexpr double kB1 = 0.5;
constexpr double kB2 = 1.0;
constexpr double kTRef = 600.0;
constexpr double kTMin = 500.0;
constexpr double kTMax = 700.0;
constexpr double kArrhenius = 2400.0;

/// The byte-pin query's temperature: T_ref itself, strictly inside the
/// interval, so the laws are exactly (lambda_1_ref, lambda_2_ref) and the
/// memcmp pins the MAP and not the exponential's last bit.
constexpr double kAnchorTemperature = kTRef;
/// A second, different in-interval temperature for the rescaling half.
constexpr double kRescaleTemperature = 550.0;
/// The rescale comparison's relative tolerance. The test's transcription is
/// the ABI's own expression, so agreement is expected to roundoff; the bound
/// only tolerates a compiler's last-bit choice.
constexpr double kRescaleRelTol = 1e-13;

/// The T-feedback policy fixture: the cap is small enough that the ordinary
/// macro increment violates it, which is how the refusal is EXERCISED rather
/// than assumed (the fission-gas frozen-path lesson).
constexpr double kHtauMax = 0.1;
constexpr int kSubMax = 4;
/// A cap that cannot bind, for the cases that are about something else.
constexpr int kSubMaxLoose = 1000;

/// The T0 clock fixture: micro time per macro second, and the macro step.
constexpr double kClockScale = 0.25;
constexpr double kMacroDt = 2.0;
/// The T-feedback tau fixture's macro step (small enough for the loose cap).
constexpr double kFeedbackDt = 0.4;

/// A clock scale and a macro step whose product underflows to EXACTLY zero:
/// 1e-400 rounds to 0, so the underflow refusal is deterministic.
constexpr double kUnderflowClockScale = 1e-200;
constexpr double kUnderflowDt = 1e-200;

/// The property map this gate drives: VoigtMixture, the production map of the
/// first new fixture (design section 3, stated there and not re-decided here).
constexpr int kMapId = AL_MICRO_MAP_VOIGT_MIXTURE;
/// The coexistence pair both the handle and the direct M6 call use.
constexpr double kC1 = -1.0;
constexpr double kC2 = 1.0;

/// The planted microstructure: phi = offset + amplitude cos(2 pi x/Lx)
/// cos(2 pi y/Ly) + a third mode. The third mode is what breaks the
/// x-y symmetry, so a transposed export cannot pass the byte pin; the cosine
/// product puts an EXACT stationary point inside the band, at the negative
/// extremum (phi = -0.45), which is how the sub-floor fallback runs without a
/// NaN (a non-finite field is refused by M6, not fallen back).
constexpr double kPhiOffset = 0.6;
constexpr double kPhiAmplitude = 1.2;
constexpr double kPhiSkew = 0.15;

/// The thermal fixture's two parameters (the thermal kind requires both).
double g_thermal_parameters[2] = {kLambda1Ref, kLambda2Ref};

/**
 * \brief One boolean assertion, named in the failure line.
 * \param ok   The condition.
 * \param what What the check means, for the failure message.
 */
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    std::fflush(stderr);
  }
}

/**
 * \brief True when `text` contains `needle`.
 * \param text   The haystack.
 * \param needle The needle.
 * \return True on a substring match.
 */
bool contains(const std::string& text, const char* needle) {
  return text.find(needle) != std::string::npos;
}

/// The SELF communicator as the house's opaque `void*` (the sanctioned cast).
/// \return MPI_COMM_SELF, type-erased.
void* self_comm() { return reinterpret_cast<void*>(MPI_COMM_SELF); }

/**
 * \brief Read the handle's last recorded refusal.
 * \param handle The handle.
 * \return The message, or a marker when even the read was refused.
 */
std::string last_error_of(alouette_micro* handle) {
  char buffer[1024] = {0};
  if (alouette_micro_last_error(handle, buffer, sizeof buffer) != AL_MICRO_OK) {
    return std::string("<alouette_micro_last_error was refused>");
  }
  return std::string(buffer);
}

/**
 * \brief Assert a call's code and its message's distinguishing substring.
 * \param label    What the check means, for the failure message.
 * \param code     The code the call returned.
 * \param expected The code the contract promises.
 * \param handle   The handle (for the recorded message).
 * \param needle   The substring the message must carry, or NULL to skip it.
 */
void expect(const char* label, int code, int expected, alouette_micro* handle,
            const char* needle) {
  check(code == expected, std::string(label) + ": expected code " +
                              std::to_string(expected) + ", got " +
                              std::to_string(code) + " (" +
                              last_error_of(handle) + ")");
  if (needle != nullptr) {
    check(contains(last_error_of(handle), needle),
          std::string(label) + ": the message lacks '" + needle + "': " +
              last_error_of(handle));
  }
}

/**
 * \brief Assert that a configuration is refused with a message naming why.
 * \param label  What the refusal case is, for the failure message.
 * \param config The configuration to try.
 * \param needle The distinguishing substring the message must carry.
 */
void expect_create_refused(const char* label,
                           const alouette_micro_config& config,
                           const char* needle) {
  char err[1024] = {0};
  alouette_micro* handle =
      alouette_micro_create(&config, self_comm(), err, sizeof err);
  check(handle == nullptr,
        std::string("create accepted a configuration that must be refused: ") +
            label);
  if (handle != nullptr) {
    alouette_micro_destroy(handle);
  }
  const std::string message(err);
  check(contains(message, needle),
        std::string("the create refusal for '") + label + "' lacks '" + needle +
            "': " + message);
}

/// The T0 thermal fixture: a 16 x 16 cell of uniform lambda.
/// \return The configuration.
alouette_micro_config thermal_config() {
  alouette_micro_config config{};
  config.kind = AL_MICRO_THERMAL;
  config.dim = 2;
  config.nx = kN;
  config.ny = kN;
  config.nz = 1;
  config.lx = kTwoPi;
  config.ly = kTwoPi;
  config.model = nullptr;
  config.parameters = g_thermal_parameters;
  config.n_parameters = 2;
  config.phases = 0;
  config.coexistence[0] = kC1;
  config.coexistence[1] = kC2;
  config.clock_scale = kClockScale;
  config.seed = 42;
  config.n_sub = 1;
  config.case_selector = AL_MICRO_CASE_T0;
  return config;
}

/// The T0 phase-field fixture: spinodal_ch on a 16 x 16 periodic cell.
/// \return The configuration.
alouette_micro_config phase_field_config() {
  alouette_micro_config config{};
  config.kind = AL_MICRO_PHASE_FIELD;
  config.dim = 2;
  config.nx = kN;
  config.ny = kN;
  config.nz = 1;
  config.lx = kTwoPi;
  config.ly = kTwoPi;
  config.model = "spinodal_ch";
  config.parameters = nullptr;
  config.n_parameters = 0;
  config.phases = 0;
  config.coexistence[0] = kC1;
  config.coexistence[1] = kC2;
  config.clock_scale = kClockScale;
  config.seed = 7;
  config.n_sub = 1;
  config.case_selector = AL_MICRO_CASE_T0;
  return config;
}

/**
 * \brief A VALID configuration for one temperature case, on `spinodal_ch`.
 * \param case_id AL_MICRO_CASE_T_LAMBDA or AL_MICRO_CASE_T_FEEDBACK.
 * \return The configuration (the feedback-only fields are filled only for
 *         T_FEEDBACK, so T-lambda's neutral zeros are the accepted form).
 */
alouette_micro_config temperature_config(int case_id) {
  alouette_micro_config config = phase_field_config();
  config.case_selector = case_id;
  config.lambda_1_ref = kLambda1Ref;
  config.lambda_2_ref = kLambda2Ref;
  config.b_1 = kB1;
  config.b_2 = kB2;
  config.t_ref = kTRef;
  config.t_min = kTMin;
  config.t_max = kTMax;
  config.map_id = kMapId;
  if (case_id == AL_MICRO_CASE_T_FEEDBACK) {
    config.arrhenius_a = kArrhenius;
    config.h_tau_max = kHtauMax;
    config.n_sub_max = kSubMaxLoose;
  }
  return config;
}

/**
 * \brief A temperature-case configuration on the THERMAL kind (a refusal case).
 *
 * The thermal branch of validate_config requires exactly two parameters and no
 * model name, so those are supplied: the ONLY remaining defect is the case's
 * own kind requirement, which is what the refusal must name.
 *
 * \param case_id AL_MICRO_CASE_T_LAMBDA or AL_MICRO_CASE_T_FEEDBACK.
 * \return The configuration.
 */
alouette_micro_config thermal_temperature_config(int case_id) {
  alouette_micro_config config = temperature_config(case_id);
  config.kind = AL_MICRO_THERMAL;
  config.model = nullptr;
  config.parameters = g_thermal_parameters;
  config.n_parameters = 2;
  config.phases = 0;
  return config;
}

/**
 * \brief Install a full phase-field state (`n_fields` C-order blocks).
 * \param handle The phase-field handle.
 * \param fields The state, one field per block, x fastest.
 * \return The call's code.
 */
int install_state(alouette_micro* handle, const std::vector<double>& fields) {
  const int dims[2] = {kN, kN};
  return alouette_micro_set_microstructure(handle, fields.data(), 2, dims);
}

/**
 * \brief Build the planted phase field: a band crossing the coexistence
 *        interval, a pure region, and an exact stationary point inside the
 *        band.
 * \return kN*kN values, C order with x fastest.
 */
std::vector<double> planted_field() {
  std::vector<double> phi(static_cast<std::size_t>(kN) * kN, 0.0);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      const double x = kTwoPi * static_cast<double>(i) /
                       static_cast<double>(kN);
      const double y = kTwoPi * static_cast<double>(j) /
                       static_cast<double>(kN);
      phi[static_cast<std::size_t>(j) * kN + i] =
          kPhiOffset + kPhiAmplitude * std::cos(x) * std::cos(y) +
          kPhiSkew * std::cos(2.0 * x);
    }
  }
  return phi;
}

/**
 * \brief Copy a local field into a caller buffer in the ABI's C order.
 * \param field The source field.
 * \param out   The destination, nz*ny*nx doubles, x fastest.
 */
void export_field(const Field<double>& field, double* out) {
  const int nx = field.extent(0);
  const int ny = field.extent(1);
  const int nz = field.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        out[(static_cast<std::size_t>(k) * ny + j) * nx + i] =
            field.host(i, j, k);
      }
    }
  }
}

/// The maximum relative difference of two equal-length arrays.
/// \param a   The first array.
/// \param b   The second array.
/// \param n   The number of entries.
/// \return max |a - b| / max(1, |b|) over the entries.
double max_relative_difference(const double* a, const double* b,
                               std::size_t n) {
  double worst = 0.0;
  for (std::size_t e = 0; e < n; ++e) {
    const double scale = (std::abs(b[e]) > 1.0) ? std::abs(b[e]) : 1.0;
    const double relative = std::abs(a[e] - b[e]) / scale;
    if (relative > worst) {
      worst = relative;
    }
  }
  return worst;
}

/**
 * \brief The selector matrix: unset refused, T0 accepted both kinds, the
 *        temperature cases refused off `spinodal_ch` and off the phase-field
 *        kind.
 */
void run_selector_matrix() {
  {
    // A zero-initialized configuration carries AL_MICRO_CASE_UNSET: there is
    // no implicit T0, and the message names both the selector and T0's id.
    alouette_micro_config config{};
    expect_create_refused("zero-initialized config", config,
                          "AL_MICRO_CASE_UNSET");
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle == nullptr, "a zero-initialized config was accepted");
    alouette_micro_destroy(handle);
    check(contains(std::string(err), "AL_MICRO_CASE_T0"),
          std::string("the unset-selector message does not name T0's explicit "
                      "id: ") +
              err);
  }
  {
    // An out-of-range integer is not a case.
    alouette_micro_config config = phase_field_config();
    config.case_selector = 7;
    expect_create_refused("selector 7", config, "case selector");
  }
  {
    // T0 is accepted on both kinds.
    alouette_micro_config config = thermal_config();
    char err[1024] = {0};
    alouette_micro* thermal =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(thermal != nullptr,
          std::string("T0 was refused on the thermal kind: ") + err);
    alouette_micro_destroy(thermal);
    config = phase_field_config();
    alouette_micro* phase =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(phase != nullptr,
          std::string("T0 was refused on the phase-field kind: ") + err);
    alouette_micro_destroy(phase);
  }
  const int temperature_cases[2] = {AL_MICRO_CASE_T_LAMBDA,
                                    AL_MICRO_CASE_T_FEEDBACK};
  for (const int case_id : temperature_cases) {
    {
      alouette_micro_config config = thermal_temperature_config(case_id);
      expect_create_refused("temperature case on the thermal kind", config,
                            "AL_MICRO_PHASE_FIELD");
    }
    {
      alouette_micro_config config = temperature_config(case_id);
      config.model = "fission_gas";
      config.phases = 2;
      expect_create_refused("temperature case on fission_gas", config,
                            "spinodal_ch");
    }
  }
}

/**
 * \brief The law/interval matrix: one refusal per defect, all at create.
 */
void run_law_matrix() {
  const int lambda = AL_MICRO_CASE_T_LAMBDA;
  const int feedback = AL_MICRO_CASE_T_FEEDBACK;
  {
    alouette_micro_config config = temperature_config(lambda);
    config.lambda_1_ref = 0.0;
    expect_create_refused("zero lambda_1_ref", config,
                          "lambda_1_ref must be finite and positive");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.lambda_2_ref = -kLambda2Ref;
    expect_create_refused("negative lambda_2_ref", config,
                          "lambda_2_ref must be finite and positive");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.b_1 = std::numeric_limits<double>::quiet_NaN();
    expect_create_refused("NaN b_1", config, "b_1 must be finite");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.b_2 = std::numeric_limits<double>::infinity();
    expect_create_refused("infinite b_2", config, "b_2 must be finite");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.t_min = 0.0;
    expect_create_refused("zero t_min", config,
                          "t_min must be finite and positive");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.t_min = kTMax;
    expect_create_refused("t_min >= t_max", config, "t_min must be < t_max");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.t_ref = kTMin;
    expect_create_refused("t_ref on the lower endpoint", config,
                          "t_ref must be strictly inside");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.t_ref = kTMax;
    expect_create_refused("t_ref on the upper endpoint", config,
                          "t_ref must be strictly inside");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.t_ref = 2.0 * kTMax;
    expect_create_refused("t_ref outside the interval", config,
                          "t_ref must be strictly inside");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.map_id = AL_MICRO_MAP_VOIGT_MIXTURE + 1;
    expect_create_refused("map_id above the range", config, "map_id");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.map_id = -1;
    expect_create_refused("negative map_id", config, "map_id");
  }
  {
    // The full-interval check, not just the reference point: a huge but
    // FINITE b_1 drives lambda_1 to zero at the hot endpoint.
    alouette_micro_config config = temperature_config(lambda);
    config.b_1 = 1.0e5;
    expect_create_refused("pathological b_1", config, "declared interval");
  }
  {
    // T-lambda refuses the feedback-only fields outright, so a configuration
    // cannot look like it asks for feedback and silently get T-lambda.
    alouette_micro_config config = temperature_config(lambda);
    config.arrhenius_a = kArrhenius;
    expect_create_refused("T-lambda with A != 0", config, "arrhenius_a");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.h_tau_max = kHtauMax;
    expect_create_refused("T-lambda with h_tau_max != 0", config, "h_tau_max");
  }
  {
    alouette_micro_config config = temperature_config(lambda);
    config.n_sub_max = kSubMax;
    expect_create_refused("T-lambda with n_sub_max != 0", config, "n_sub_max");
  }
  {
    alouette_micro_config config = temperature_config(feedback);
    config.h_tau_max = 0.0;
    expect_create_refused("T-feedback with zero h_tau_max", config,
                          "h_tau_max must be finite and positive");
  }
  {
    alouette_micro_config config = temperature_config(feedback);
    config.h_tau_max = -kHtauMax;
    expect_create_refused("T-feedback with negative h_tau_max", config,
                          "h_tau_max must be finite and positive");
  }
  {
    alouette_micro_config config = temperature_config(feedback);
    config.n_sub_max = 0;
    expect_create_refused("T-feedback with n_sub_max < 1", config,
                          "n_sub_max");
  }
  {
    alouette_micro_config config = temperature_config(feedback);
    config.arrhenius_a = -1.0;
    expect_create_refused("T-feedback with negative A", config, "arrhenius_a");
  }
  {
    alouette_micro_config config = temperature_config(feedback);
    config.arrhenius_a = std::numeric_limits<double>::quiet_NaN();
    expect_create_refused("T-feedback with NaN A", config, "arrhenius_a");
  }
  {
    // The r(T) endpoint check: a huge A drives r to zero at the cold endpoint
    // and to infinity at the hot one.
    alouette_micro_config config = temperature_config(feedback);
    config.arrhenius_a = 1.0e7;
    expect_create_refused("pathological A (r off the interval)", config,
                          "r(T) is not finite and positive");
  }
}

/**
 * \brief Case 3 with A = 0 is valid and advances with r identically 1.
 */
void run_zero_arrhenius() {
  alouette_micro_config config = temperature_config(AL_MICRO_CASE_T_FEEDBACK);
  config.arrhenius_a = 0.0;
  config.n_sub_max = kSubMaxLoose;
  char err[1024] = {0};
  alouette_micro* handle =
      alouette_micro_create(&config, self_comm(), err, sizeof err);
  check(handle != nullptr,
        std::string("T-feedback with A = 0 was refused: ") + err);
  if (handle == nullptr) {
    return;
  }
  alouette_macro_state macro{};
  macro.temperature = kTRef;
  macro.dt = kFeedbackDt;
  expect("A = 0 macro state", alouette_micro_set_macro_state(handle, &macro),
         AL_MICRO_OK, handle, nullptr);
  expect("A = 0 advance", alouette_micro_advance(handle), AL_MICRO_OK, handle,
         nullptr);
  double tau = -1.0;
  expect("A = 0 tau", alouette_micro_tau(handle, &tau), AL_MICRO_OK, handle,
         nullptr);
  check(tau == kClockScale * kFeedbackDt,
        "A = 0 must recover clock_scale * dt exactly (r is identically 1); got " +
            std::to_string(tau));
  alouette_micro_destroy(handle);
}

/**
 * \brief The case-gated set_macro_state contract, including the transactional
 *        property of every refusal.
 */
void run_macro_state_matrix() {
  {
    // T0 keeps the v1 refusal, code and substring.
    alouette_micro_config config = phase_field_config();
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr, std::string("the T0 create failed: ") + err);
    if (handle != nullptr) {
      alouette_macro_state macro{};
      macro.temperature = 300.0;
      macro.dt = kMacroDt;
      expect("T0 non-zero temperature",
             alouette_micro_set_macro_state(handle, &macro), AL_MICRO_ESTATE,
             handle, "non-zero macro temperature");
      // Usable after the refusal: a zero-temperature state is accepted.
      macro.temperature = 0.0;
      expect("T0 valid state", alouette_micro_set_macro_state(handle, &macro),
             AL_MICRO_OK, handle, nullptr);
      alouette_micro_destroy(handle);
    }
  }
  {
    // T-lambda: zero, outside, and the INCLUDING endpoints of the interval.
    alouette_micro_config config = temperature_config(AL_MICRO_CASE_T_LAMBDA);
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the T-lambda create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.dt = kMacroDt;
    macro.temperature = 0.0;
    expect("T-lambda zero temperature",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_EINVAL,
           handle, "macro temperature is unset (zero)");
    macro.temperature = kTMin - 1.0;
    expect("T-lambda below the interval",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_EINVAL,
           handle, "outside the declared interval");
    macro.temperature = kTMax + 1.0;
    expect("T-lambda above the interval",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_EINVAL,
           handle, "outside the declared interval");
    macro.temperature = kTMin;
    expect("T-lambda at t_min", alouette_micro_set_macro_state(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    macro.temperature = kTMax;
    expect("T-lambda at t_max", alouette_micro_set_macro_state(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    macro.temperature = kRescaleTemperature;
    expect("T-lambda mid-interval",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_OK, handle,
           nullptr);
    expect("T-lambda advance", alouette_micro_advance(handle), AL_MICRO_OK,
           handle, nullptr);
    alouette_micro_destroy(handle);
  }
  {
    // T-feedback: the resource cap is refused AT set_macro_state, the handle
    // stays usable, and a smaller macro step succeeds.
    alouette_micro_config config = temperature_config(AL_MICRO_CASE_T_FEEDBACK);
    config.h_tau_max = kHtauMax;
    config.n_sub_max = kSubMax;
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the T-feedback create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.temperature = kTRef;
    macro.dt = kMacroDt;
    expect("T-feedback resource cap",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_EINVAL,
           handle, "n_sub_max");
    check(contains(last_error_of(handle), "smaller macro step"),
          "the resource-cap refusal does not request a smaller macro step: " +
              last_error_of(handle));
    macro.dt = kHtauMax;
    expect("T-feedback valid state after the cap refusal",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_OK, handle,
           nullptr);
    expect("T-feedback advance", alouette_micro_advance(handle), AL_MICRO_OK,
           handle, nullptr);
    alouette_micro_destroy(handle);
  }
  {
    // T-feedback: an effective increment that underflows to zero is refused,
    // never silently accepted.
    alouette_micro_config config = temperature_config(AL_MICRO_CASE_T_FEEDBACK);
    config.clock_scale = kUnderflowClockScale;
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the underflow-fixture create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.temperature = kTRef;
    macro.dt = kUnderflowDt;
    expect("T-feedback underflow",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_EINVAL,
           handle, "underflow");
    macro.dt = 1.0;
    expect("T-feedback valid state after the underflow refusal",
           alouette_micro_set_macro_state(handle, &macro), AL_MICRO_OK, handle,
           nullptr);
    expect("T-feedback advance after the underflow refusal",
           alouette_micro_advance(handle), AL_MICRO_OK, handle, nullptr);
    alouette_micro_destroy(handle);
  }
}

/**
 * \brief The tau readback: the ACTUAL solver clock, exact under T0, equal to
 *        an independently transcribed law under T-feedback, and reset by
 *        set_microstructure.
 */
void run_tau_readback() {
  {
    alouette_micro_config config = phase_field_config();
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr, std::string("the T0 create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    const std::vector<double> initial =
        std::vector<double>(static_cast<std::size_t>(kN) * kN, 0.0);
    expect("T0 set_microstructure", install_state(handle, initial), AL_MICRO_OK,
           handle, nullptr);
    double tau = -1.0;
    expect("tau after set_microstructure", alouette_micro_tau(handle, &tau),
           AL_MICRO_OK, handle, nullptr);
    check(tau == 0.0, "the clock was not reset to 0 by set_microstructure");
    alouette_macro_state macro{};
    macro.dt = kMacroDt;
    expect("T0 state", alouette_micro_set_macro_state(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    expect("T0 advance", alouette_micro_advance(handle), AL_MICRO_OK, handle,
           nullptr);
    expect("tau after the advance", alouette_micro_tau(handle, &tau),
           AL_MICRO_OK, handle, nullptr);
    check(tau == kClockScale * kMacroDt,
          "the T0 tau is not exactly clock_scale * dt: got " +
              std::to_string(tau) + ", expected " +
              std::to_string(kClockScale * kMacroDt));
    expect("T0 set_microstructure again", install_state(handle, initial),
           AL_MICRO_OK, handle, nullptr);
    expect("tau after the second set_microstructure",
           alouette_micro_tau(handle, &tau), AL_MICRO_OK, handle, nullptr);
    check(tau == 0.0, "the second set_microstructure did not reset the clock");
    alouette_micro_destroy(handle);
  }
  {
    // T-feedback: tau equals an INDEPENDENTLY transcribed clock law.
    alouette_micro_config config = temperature_config(AL_MICRO_CASE_T_FEEDBACK);
    config.n_sub_max = kSubMaxLoose;
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the T-feedback create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.temperature = kRescaleTemperature;
    macro.dt = kFeedbackDt;
    expect("T-feedback state", alouette_micro_set_macro_state(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    expect("T-feedback advance", alouette_micro_advance(handle), AL_MICRO_OK,
           handle, nullptr);
    double tau = -1.0;
    expect("T-feedback tau", alouette_micro_tau(handle, &tau), AL_MICRO_OK,
           handle, nullptr);
    const double rate = std::exp(
        -kArrhenius * (1.0 / kRescaleTemperature - 1.0 / kTRef));
    const double expected = kClockScale * rate * kFeedbackDt;
    check(tau == expected,
          "the T-feedback tau is not clock_scale * r(T) * dt: got " +
              std::to_string(tau) + ", expected " + std::to_string(expected));
    alouette_micro_destroy(handle);
  }
  {
    // The thermal kind has no micro clock.
    alouette_micro_config config = thermal_config();
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr, std::string("the thermal create failed: ") + err);
    if (handle != nullptr) {
      double tau = -1.0;
      expect("thermal tau", alouette_micro_tau(handle, &tau), AL_MICRO_ESTATE,
             handle, "thermal kind");
      check(tau == -1.0, "the refused tau readback wrote its output");
      alouette_micro_destroy(handle);
    }
  }
  {
    // The NULL output is an input refusal (and the handle stays usable).
    alouette_micro_config config = phase_field_config();
    char err[1024] = {0};
    alouette_micro* handle =
        alouette_micro_create(&config, self_comm(), err, sizeof err);
    check(handle != nullptr, std::string("the T0 create failed: ") + err);
    if (handle != nullptr) {
      expect("NULL tau output", alouette_micro_tau(handle, nullptr),
             AL_MICRO_EINVAL, handle, "must not be NULL");
      alouette_micro_destroy(handle);
    }
  }
}

/**
 * \brief THE ANTI-MIRROR PIN: the property query's field and counts against a
 *        direct M6 call, plus the law rescaling and the case refusal.
 */
void run_property_pin() {
  const std::vector<double> phi = planted_field();
  const std::size_t cells = static_cast<std::size_t>(kN) * kN;

  // The direct M6 reference: the SAME coexistence pair, the SAME slab, the
  // same map id, the test's own export loop. The test links alouette_core and
  // calls the production map, which is the point: the ABI must go THROUGH it.
  SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  PhaseFieldMap map(grid, self_comm(), kC1, kC2);
  Field<double> phi_field("phi", kN, kN);
  for (int j = 0; j < kN; ++j) {
    for (int i = 0; i < kN; ++i) {
      phi_field.host(i, j, 0) = phi[static_cast<std::size_t>(j) * kN + i];
    }
  }
  const InterfaceGeometry geometry = map.compute(phi_field);
  check(geometry.band_voxels > 0,
        "the planted field has no band voxel: the fixture does not exercise "
        "the lever rule");
  check(geometry.fallback_voxels > 0,
        "the planted field triggers no sub-floor fallback: the fixture does not "
        "exercise the counted fallback");
  const ScalarMap scalar_map = static_cast<ScalarMap>(kMapId);
  const Field<double> direct = map.scalar_property(
      geometry, scalar_map, kLambda1Ref, kLambda2Ref);
  std::vector<double> direct_values(cells, 0.0);
  export_field(direct, direct_values.data());

  alouette_micro_config config = temperature_config(AL_MICRO_CASE_T_LAMBDA);
  char err[1024] = {0};
  alouette_micro* handle =
      alouette_micro_create(&config, self_comm(), err, sizeof err);
  check(handle != nullptr,
        std::string("the T-lambda create failed: ") + err);
  if (handle == nullptr) {
    return;
  }
  expect("property fixture set_microstructure", install_state(handle, phi),
         AL_MICRO_OK, handle, nullptr);

  // No accepted macro state: the query has no temperature to evaluate at.
  {
    std::vector<double> data(cells, 0.0);
    int dims[3] = {0, 0, 0};
    long long band = 0;
    long long fallback = 0;
    expect("property query without a macro state",
           alouette_micro_property_field(handle, data.data(), dims, &band,
                                         &fallback),
           AL_MICRO_ESTATE, handle, "no macro state");
  }

  alouette_macro_state macro{};
  macro.temperature = kAnchorTemperature;
  macro.dt = kMacroDt;
  expect("property fixture state", alouette_micro_set_macro_state(handle, &macro),
         AL_MICRO_OK, handle, nullptr);

  // The query output is NaN-prefilled: a value that survives means the query
  // left part of its buffer unwritten, which is a silent wrong answer.
  std::vector<double> data(cells, std::numeric_limits<double>::quiet_NaN());
  int dims[3] = {0, 0, 0};
  long long band = 0;
  long long fallback = 0;
  expect("property query",
         alouette_micro_property_field(handle, data.data(), dims, &band,
                                       &fallback),
         AL_MICRO_OK, handle, nullptr);
  bool all_finite = true;
  for (const double value : data) {
    if (!std::isfinite(value)) {
      all_finite = false;
    }
  }
  check(all_finite, "the property query left a non-finite value in its output");
  check(dims[0] == 1 && dims[1] == kN && dims[2] == kN,
        "the property query reported a shape other than {nz, ny, nx}");
  check(std::memcmp(data.data(), direct_values.data(),
                    cells * sizeof(double)) == 0,
        "the property field is NOT byte-identical to a direct M6 call: the "
        "query went around the production map (the mirror bug class)");
  check(band == static_cast<long long>(geometry.band_voxels),
        "the band count differs from M6's own: got " + std::to_string(band) +
            ", expected " + std::to_string(geometry.band_voxels));
  check(fallback == static_cast<long long>(geometry.fallback_voxels),
        "the fallback count differs from M6's own: got " +
            std::to_string(fallback) + ", expected " +
            std::to_string(geometry.fallback_voxels));
  gold::record("coupling_abi_v2.band_voxels", static_cast<double>(band));
  gold::record("coupling_abi_v2.fallback_voxels",
               static_cast<double>(fallback));

  // A second query at a DIFFERENT in-interval temperature returns the rescaled
  // law: the ABI evaluates lambda_i(T) itself, from ITS accepted temperature.
  macro.temperature = kRescaleTemperature;
  expect("property rescale state",
         alouette_micro_set_macro_state(handle, &macro), AL_MICRO_OK, handle,
         nullptr);
  std::vector<double> rescaled(cells, 0.0);
  int rescaled_dims[3] = {0, 0, 0};
  long long rescaled_band = 0;
  long long rescaled_fallback = 0;
  expect("property rescale query",
         alouette_micro_property_field(handle, rescaled.data(), rescaled_dims,
                                       &rescaled_band, &rescaled_fallback),
         AL_MICRO_OK, handle, nullptr);
  const double lambda_1_2 =
      kLambda1Ref * std::exp(-kB1 * (kRescaleTemperature - kTRef) / kTRef);
  const double lambda_2_2 =
      kLambda2Ref * std::exp(-kB2 * (kRescaleTemperature - kTRef) / kTRef);
  const Field<double> direct_rescaled = map.scalar_property(
      geometry, scalar_map, lambda_1_2, lambda_2_2);
  std::vector<double> direct_rescaled_values(cells, 0.0);
  export_field(direct_rescaled, direct_rescaled_values.data());
  check(std::memcmp(rescaled.data(), data.data(), cells * sizeof(double)) != 0,
        "the second query at another temperature returned the FIRST law's "
        "field: the rescaling is not wired");
  g_failures += gold::check_le(
      "coupling_abi_v2.law_rescale_rel",
      max_relative_difference(rescaled.data(), direct_rescaled_values.data(),
                              cells),
      kRescaleRelTol);
  check(rescaled_band == band && rescaled_fallback == fallback,
        "the monitors moved between two queries of the same field");

  // Caller-shaped refusals leave the handle usable.
  {
    std::vector<double> scratch(cells, 0.0);
    int scratch_dims[3] = {0, 0, 0};
    long long scratch_band = 0;
    long long scratch_fallback = 0;
    expect("property query with NULL data",
           alouette_micro_property_field(handle, nullptr, scratch_dims,
                                         &scratch_band, &scratch_fallback),
           AL_MICRO_EINVAL, handle, "must not be NULL");
    expect("property query with NULL counts",
           alouette_micro_property_field(handle, scratch.data(), scratch_dims,
                                         nullptr, nullptr),
           AL_MICRO_EINVAL, handle, "must not be NULL");
    double tau = -1.0;
    expect("usable after the NULL refusals", alouette_micro_tau(handle, &tau),
           AL_MICRO_OK, handle, nullptr);
  }
  alouette_micro_destroy(handle);

  // A T0 handle refuses the query and names its case: the SLOTH-side threshold
  // path and the T0 fingerprint stay THE T0 mechanism.
  {
    alouette_micro_config t0 = phase_field_config();
    alouette_micro* t0_handle =
        alouette_micro_create(&t0, self_comm(), err, sizeof err);
    check(t0_handle != nullptr,
          std::string("the T0 create failed: ") + err);
    if (t0_handle != nullptr) {
      std::vector<double> scratch(cells, 0.0);
      int scratch_dims[3] = {0, 0, 0};
      long long scratch_band = 0;
      long long scratch_fallback = 0;
      expect("property query on a T0 handle",
             alouette_micro_property_field(t0_handle, scratch.data(),
                                           scratch_dims, &scratch_band,
                                           &scratch_fallback),
             AL_MICRO_ESTATE, t0_handle, "AL_MICRO_CASE_T0");
      alouette_micro_destroy(t0_handle);
    }
  }
}

}  // namespace

/**
 * \brief Test entry point: the ordered host lifecycle around the v2 surface.
 * \return 0 when every check passed, non-zero otherwise.
 */
int main() {
  // The HOST owns MPI: up before alouette_micro_init, down after finalize.
  MPI_Init(nullptr, nullptr);

  static_assert(ALOUETTE_MICRO_ABI_VERSION == 2,
                "this gate pins ABI version 2; a bump needs a new gate");
  check(std::string(alouette_micro_version()) == "alouette-micro/2",
        std::string("the version string is not the ABI integer's: ") +
            alouette_micro_version());

  check(alouette_micro_init() == AL_MICRO_OK,
        "alouette_micro_init failed on a live MPI");

  run_selector_matrix();
  run_law_matrix();
  run_zero_arrhenius();
  run_macro_state_matrix();
  run_tau_readback();
  run_property_pin();

  check(alouette_micro_finalize() == AL_MICRO_OK,
        "finalize with no live handles failed");
  MPI_Finalize();

  if (g_failures == 0) {
    std::printf(
        "PASS: the ABI v2 contract (case matrix, law/interval refusals, "
        "macro-state gating, tau readback, the anti-mirror property pin)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: the ABI v2 contract (%d checks)\n", g_failures);
  return 1;
}
