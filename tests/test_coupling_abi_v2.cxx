// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_coupling_abi_v2.cxx
 * \brief The ABI v2 check: the case matrix, the law/interval refusals, the
 *        transactional macro-state contract, the micro-clock readback, the M6
 *        property query (the anti-mirror pin) and the case-3 substep/clock
 *        hardening pins.
 * \author Tommaso Barani
 */
#include "alouette/coupling/alouette_micro.h"

#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"

#include <mpi.h>

#include <sys/stat.h>
#include <unistd.h>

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

/// The effective-substep fixture (pin 1). The capped handle's floor is 1 and
/// its cap splits the increment into 4.5 substeps, so its effective count is
/// 5; the floored handle reaches the same 5 through its configured n_sub. The
/// ratio is deliberately NON-integer: an exact integer ratio can land one ulp
/// above its integer and ceil one count too high, which would make the
/// expected count ambiguous.
constexpr double kSubstepRatio = 4.5;
constexpr int kSubstepFloor = 1;
constexpr int kSubstepEquivalent = 5;
/// A cap so large that ceil(Delta_tau / h_tau_max) is 1: it cannot bind.
constexpr double kUnbindingHtauMax = 1e30;

/// The non-representable-ceiling fixture (pin 2): a FINITE POSITIVE cap so
/// small that a 2 s macro step's ceiling (~3.5e299) exceeds LLONG_MAX. The
/// state accepted after the refusal cannot be dt = 0.1 s: any cap that makes
/// the 2 s ceiling unrepresentable makes the 0.1 s ceiling ~1.7e298 too, so
/// this fixture's valid state is a step whose
/// `Delta_tau <= h_tau_max * n_sub_max = 1e-297` (dt = 1e-297 gives 174
/// substeps).
constexpr double kTinyHtauMax = 1e-300;
constexpr double kTinyAcceptedDt = 1e-297;

/// The +inf-increment fixture (pin 3). The overflow needs
/// clock_scale * r(550) > 1 before DBL_MAX; 0.25 * 0.695 is far below 1, so
/// the scale is lifted to 4 (2.78 * 1e308 overflows). dt itself is finite and
/// positive, so it passes the common validation and only the effective
/// increment overflows, which is the branch under test.
constexpr double kOverflowClockScale = 4.0;
constexpr double kOverflowDt = 1e308;
constexpr double kPostOverflowDt = 1.0;

/// The case-invariance fixture's macro step (pin 4).
constexpr double kPropertyDt = 1.0;
/// The T-lambda clock-invariance fixture's second temperature (pin 7),
/// strictly inside the declared [500, 700] K interval.
constexpr double kWarmTemperature = 650.0;

/// The number of accepted advances the checkpoint round trip accumulates
/// (pin 5).
constexpr int kFeedbackAdvances = 3;
/// The scratch root for the checkpoint round trip: the session's writable
/// temp directory. The pid is appended to the file name so a parallel ctest
/// launch cannot collide on it.
constexpr const char* kScratchDirectory = "/tmp/opencode";

/// The property map this check drives: VoigtMixture, the production map of the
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
void* selfComm() { return reinterpret_cast<void*>(MPI_COMM_SELF); }

/**
 * \brief Read the handle's last recorded refusal.
 * \param handle The handle.
 * \return The message, or a marker when even the read was refused.
 */
std::string lastErrorOf(alouette_micro* handle) {
  char buffer[1024] = {0};
  if (alouetteMicroLastError(handle, buffer, sizeof buffer) != AL_MICRO_OK) {
    return std::string("<alouetteMicroLastError was refused>");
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
                              lastErrorOf(handle) + ")");
  if (needle != nullptr) {
    check(contains(lastErrorOf(handle), needle),
          std::string(label) + ": the message lacks '" + needle + "': " +
              lastErrorOf(handle));
  }
}

/**
 * \brief Assert that a configuration is refused with a message naming why.
 * \param label  What the refusal case is, for the failure message.
 * \param config The configuration to try.
 * \param needle The distinguishing substring the message must carry.
 */
void expectCreateRefused(const char* label,
                           const alouette_micro_config& config,
                           const char* needle) {
  char err[1024] = {0};
  alouette_micro* handle =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(handle == nullptr,
        std::string("create accepted a configuration that must be refused: ") +
            label);
  if (handle != nullptr) {
    alouetteMicroDestroy(handle);
  }
  const std::string message(err);
  check(contains(message, needle),
        std::string("the create refusal for '") + label + "' lacks '" + needle +
            "': " + message);
}

/**
 * \brief Create a handle on the SELF communicator, reporting a refusal.
 * \param config The configuration (create copies every pointer member).
 * \param label  What the create is for, for the failure message.
 * \return The handle, or NULL when create refused (already reported).
 */
alouette_micro* createHandle(const alouette_micro_config& config,
                              const char* label) {
  char err[1024] = {0};
  alouette_micro* handle =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(handle != nullptr, std::string(label) + ": " + err);
  return handle;
}

/**
 * \brief Accept one macro state, asserting AL_MICRO_OK.
 * \param handle      The handle.
 * \param temperature The macro temperature (K).
 * \param time        The macro clock (s).
 * \param dt          The macro step (s).
 */
void acceptState(alouette_micro* handle, double temperature, double time,
                  double dt) {
  alouette_macro_state macro{};
  macro.temperature = temperature;
  macro.time = time;
  macro.dt = dt;
  expect("macro state accepted", alouetteMicroSetMacroState(handle, &macro),
         AL_MICRO_OK, handle, nullptr);
}

/**
 * \brief The v1 no-mutation assertion: a refused set_macro_state stored
 *        nothing, so the advance is the "no macro state" refusal.
 * \param handle The handle.
 * \param label  What the check means, for the failure message.
 */
void expectNoMacroState(alouette_micro* handle, const char* label) {
  expect(label, alouetteMicroAdvance(handle), AL_MICRO_ESTATE, handle,
         "no macro state");
}

/**
 * \brief Read the evolved field `u0` into a caller buffer.
 * \param handle The phase-field handle.
 * \param out    The destination, nz*ny*nx doubles, x fastest.
 * \param dims   Output: {nz, ny, nx}.
 */
void readU0(alouette_micro* handle, double* out, int* dims) {
  expect("field(u0)", alouetteMicroField(handle, "u0", out, dims),
         AL_MICRO_OK, handle, nullptr);
}

/**
 * \brief Read the handle's micro clock.
 * \param handle The phase-field handle.
 * \return The clock (micro time), or -1 when the readback was refused.
 */
double readTau(alouette_micro* handle) {
  double tau = -1.0;
  expect("tau readback", alouetteMicroTau(handle, &tau), AL_MICRO_OK, handle,
         nullptr);
  return tau;
}

/**
 * \brief The T-feedback clock law, transcribed independently of the ABI:
 *        `Delta_tau = clock_scale * exp[-A (1/T - 1/T_ref)] * dt`.
 * \param temperature The accepted macro temperature (K).
 * \param dt          The macro step (s).
 * \param clock_scale The handle's clock scale.
 * \return The effective micro increment.
 */
double feedbackIncrement(double temperature, double dt, double clock_scale) {
  const double rate =
      std::exp(-kArrhenius * (1.0 / temperature - 1.0 / kTRef));
  return clock_scale * rate * dt;
}

/**
 * \brief Build the checkpoint scratch path: the session's temp root plus this
 *        process's pid, so a parallel ctest launch cannot collide on the name.
 * \param buffer The destination.
 * \param size   Its capacity in bytes.
 */
void scratchCheckpointPath(char* buffer, std::size_t size) {
  std::snprintf(buffer, size, "%s/alouette_coupling_abi_v2_%ld.h5",
                kScratchDirectory, static_cast<long>(::getpid()));
}

/// The T0 thermal fixture: a 16 x 16 cell of uniform lambda.
/// \return The configuration.
alouette_micro_config thermalConfig() {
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
alouette_micro_config phaseFieldConfig() {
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
alouette_micro_config temperatureConfig(int case_id) {
  alouette_micro_config config = phaseFieldConfig();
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
 * The thermal branch of validateConfig requires exactly two parameters and no
 * model name, so those are supplied: the ONLY remaining defect is the case's
 * own kind requirement, which is what the refusal must name.
 *
 * \param case_id AL_MICRO_CASE_T_LAMBDA or AL_MICRO_CASE_T_FEEDBACK.
 * \return The configuration.
 */
alouette_micro_config thermalTemperatureConfig(int case_id) {
  alouette_micro_config config = temperatureConfig(case_id);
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
int installState(alouette_micro* handle, const std::vector<double>& fields) {
  const int dims[2] = {kN, kN};
  return alouetteMicroSetMicrostructure(handle, fields.data(), 2, dims);
}

/**
 * \brief Build the planted phase field: a band crossing the coexistence
 *        interval, a pure region, and an exact stationary point inside the
 *        band.
 * \return kN*kN values, C order with x fastest.
 */
std::vector<double> plantedField() {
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
void exportField(const Field<double>& field, double* out) {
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
double maxRelativeDifference(const double* a, const double* b,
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
void runSelectorMatrix() {
  {
    // A zero-initialized configuration carries AL_MICRO_CASE_UNSET: there is
    // no implicit T0, and the message names both the selector and T0's id.
    alouette_micro_config config{};
    expectCreateRefused("zero-initialized config", config,
                          "AL_MICRO_CASE_UNSET");
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle == nullptr, "a zero-initialized config was accepted");
    alouetteMicroDestroy(handle);
    check(contains(std::string(err), "AL_MICRO_CASE_T0"),
          std::string("the unset-selector message does not name T0's explicit "
                      "id: ") +
              err);
  }
  {
    // An out-of-range integer is not a case.
    alouette_micro_config config = phaseFieldConfig();
    config.case_selector = 7;
    expectCreateRefused("selector 7", config, "case selector");
  }
  {
    // T0 is accepted on both kinds.
    alouette_micro_config config = thermalConfig();
    char err[1024] = {0};
    alouette_micro* thermal =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(thermal != nullptr,
          std::string("T0 was refused on the thermal kind: ") + err);
    alouetteMicroDestroy(thermal);
    config = phaseFieldConfig();
    alouette_micro* phase =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(phase != nullptr,
          std::string("T0 was refused on the phase-field kind: ") + err);
    alouetteMicroDestroy(phase);
  }
  const int temperature_cases[2] = {AL_MICRO_CASE_T_LAMBDA,
                                    AL_MICRO_CASE_T_FEEDBACK};
  for (const int case_id : temperature_cases) {
    {
      alouette_micro_config config = thermalTemperatureConfig(case_id);
      expectCreateRefused("temperature case on the thermal kind", config,
                            "AL_MICRO_PHASE_FIELD");
    }
    {
      alouette_micro_config config = temperatureConfig(case_id);
      config.model = "fission_gas";
      config.phases = 2;
      expectCreateRefused("temperature case on fission_gas", config,
                            "spinodal_ch");
    }
  }
}

/**
 * \brief The law/interval matrix: one refusal per defect, all at create.
 */
void runLawMatrix() {
  const int lambda = AL_MICRO_CASE_T_LAMBDA;
  const int feedback = AL_MICRO_CASE_T_FEEDBACK;
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.lambda_1_ref = 0.0;
    expectCreateRefused("zero lambda_1_ref", config,
                          "lambda_1_ref must be finite and positive");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.lambda_2_ref = -kLambda2Ref;
    expectCreateRefused("negative lambda_2_ref", config,
                          "lambda_2_ref must be finite and positive");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.b_1 = std::numeric_limits<double>::quiet_NaN();
    expectCreateRefused("NaN b_1", config, "b_1 must be finite");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.b_2 = std::numeric_limits<double>::infinity();
    expectCreateRefused("infinite b_2", config, "b_2 must be finite");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.t_min = 0.0;
    expectCreateRefused("zero t_min", config,
                          "t_min must be finite and positive");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.t_min = kTMax;
    expectCreateRefused("t_min >= t_max", config, "t_min must be < t_max");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.t_ref = kTMin;
    expectCreateRefused("t_ref on the lower endpoint", config,
                          "t_ref must be strictly inside");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.t_ref = kTMax;
    expectCreateRefused("t_ref on the upper endpoint", config,
                          "t_ref must be strictly inside");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.t_ref = 2.0 * kTMax;
    expectCreateRefused("t_ref outside the interval", config,
                          "t_ref must be strictly inside");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.map_id = AL_MICRO_MAP_VOIGT_MIXTURE + 1;
    expectCreateRefused("map_id above the range", config, "map_id");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.map_id = -1;
    expectCreateRefused("negative map_id", config, "map_id");
  }
  {
    // The full-interval check, not just the reference point: a huge but
    // FINITE b_1 drives lambda_1 to zero at the hot endpoint.
    alouette_micro_config config = temperatureConfig(lambda);
    config.b_1 = 1.0e5;
    expectCreateRefused("pathological b_1", config, "declared interval");
  }
  {
    // T-lambda refuses the feedback-only fields outright, so a configuration
    // cannot look like it asks for feedback and silently get T-lambda.
    alouette_micro_config config = temperatureConfig(lambda);
    config.arrhenius_a = kArrhenius;
    expectCreateRefused("T-lambda with A != 0", config, "arrhenius_a");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.h_tau_max = kHtauMax;
    expectCreateRefused("T-lambda with h_tau_max != 0", config, "h_tau_max");
  }
  {
    alouette_micro_config config = temperatureConfig(lambda);
    config.n_sub_max = kSubMax;
    expectCreateRefused("T-lambda with n_sub_max != 0", config, "n_sub_max");
  }
  {
    alouette_micro_config config = temperatureConfig(feedback);
    config.h_tau_max = 0.0;
    expectCreateRefused("T-feedback with zero h_tau_max", config,
                          "h_tau_max must be finite and positive");
  }
  {
    alouette_micro_config config = temperatureConfig(feedback);
    config.h_tau_max = -kHtauMax;
    expectCreateRefused("T-feedback with negative h_tau_max", config,
                          "h_tau_max must be finite and positive");
  }
  {
    alouette_micro_config config = temperatureConfig(feedback);
    config.n_sub_max = 0;
    expectCreateRefused("T-feedback with n_sub_max < 1", config,
                          "n_sub_max");
  }
  {
    alouette_micro_config config = temperatureConfig(feedback);
    config.arrhenius_a = -1.0;
    expectCreateRefused("T-feedback with negative A", config, "arrhenius_a");
  }
  {
    alouette_micro_config config = temperatureConfig(feedback);
    config.arrhenius_a = std::numeric_limits<double>::quiet_NaN();
    expectCreateRefused("T-feedback with NaN A", config, "arrhenius_a");
  }
  {
    // The r(T) endpoint check: a huge A drives r to zero at the cold endpoint
    // and to infinity at the hot one.
    alouette_micro_config config = temperatureConfig(feedback);
    config.arrhenius_a = 1.0e7;
    expectCreateRefused("pathological A (r off the interval)", config,
                          "r(T) is not finite and positive");
  }
}

/**
 * \brief Case 3 with A = 0 is valid and advances with r identically 1.
 */
void runZeroArrhenius() {
  alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  config.arrhenius_a = 0.0;
  config.n_sub_max = kSubMaxLoose;
  char err[1024] = {0};
  alouette_micro* handle =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(handle != nullptr,
        std::string("T-feedback with A = 0 was refused: ") + err);
  if (handle == nullptr) {
    return;
  }
  alouette_macro_state macro{};
  macro.temperature = kTRef;
  macro.dt = kFeedbackDt;
  expect("A = 0 macro state", alouetteMicroSetMacroState(handle, &macro),
         AL_MICRO_OK, handle, nullptr);
  expect("A = 0 advance", alouetteMicroAdvance(handle), AL_MICRO_OK, handle,
         nullptr);
  double tau = -1.0;
  expect("A = 0 tau", alouetteMicroTau(handle, &tau), AL_MICRO_OK, handle,
         nullptr);
  check(tau == kClockScale * kFeedbackDt,
        "A = 0 must recover clock_scale * dt exactly (r is identically 1); got " +
            std::to_string(tau));
  alouetteMicroDestroy(handle);
}

/**
 * \brief The per-case set_macro_state contract, including the transactional
 *        property of every refusal.
 */
void runMacroStateMatrix() {
  {
    // T0 keeps the v1 refusal, code and substring.
    alouette_micro_config config = phaseFieldConfig();
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr, std::string("the T0 create failed: ") + err);
    if (handle != nullptr) {
      alouette_macro_state macro{};
      macro.temperature = 300.0;
      macro.dt = kMacroDt;
      expect("T0 non-zero temperature",
             alouetteMicroSetMacroState(handle, &macro), AL_MICRO_ESTATE,
             handle, "non-zero macro temperature");
      // Usable after the refusal: a zero-temperature state is accepted.
      macro.temperature = 0.0;
      expect("T0 valid state", alouetteMicroSetMacroState(handle, &macro),
             AL_MICRO_OK, handle, nullptr);
      alouetteMicroDestroy(handle);
    }
  }
  {
    // T-lambda: zero, outside, and the INCLUDING endpoints of the interval.
    alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_LAMBDA);
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the T-lambda create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.dt = kMacroDt;
    macro.temperature = 0.0;
    expect("T-lambda zero temperature",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL,
           handle, "macro temperature is unset (zero)");
    macro.temperature = kTMin - 1.0;
    expect("T-lambda below the interval",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL,
           handle, "outside the declared interval");
    macro.temperature = kTMax + 1.0;
    expect("T-lambda above the interval",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL,
           handle, "outside the declared interval");
    macro.temperature = kTMin;
    expect("T-lambda at t_min", alouetteMicroSetMacroState(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    macro.temperature = kTMax;
    expect("T-lambda at t_max", alouetteMicroSetMacroState(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    macro.temperature = kRescaleTemperature;
    expect("T-lambda mid-interval",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_OK, handle,
           nullptr);
    expect("T-lambda advance", alouetteMicroAdvance(handle), AL_MICRO_OK,
           handle, nullptr);
    alouetteMicroDestroy(handle);
  }
  {
    // T-feedback: the resource cap is refused AT set_macro_state, the handle
    // stays usable, and a smaller macro step succeeds.
    alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
    config.h_tau_max = kHtauMax;
    config.n_sub_max = kSubMax;
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the T-feedback create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.temperature = kTRef;
    macro.dt = kMacroDt;
    expect("T-feedback resource cap",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL,
           handle, "n_sub_max");
    check(contains(lastErrorOf(handle), "smaller macro step"),
          "the resource-cap refusal does not request a smaller macro step: " +
              lastErrorOf(handle));
    // Pin 6: the refused call stored NOTHING. The v1 pattern is the proof: the
    // advance must be the "no macro state" refusal, not a run on a partially
    // written or previously stored state.
    expectNoMacroState(handle, "advance after the resource-cap refusal");
    macro.dt = kHtauMax;
    expect("T-feedback valid state after the cap refusal",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_OK, handle,
           nullptr);
    expect("T-feedback advance", alouetteMicroAdvance(handle), AL_MICRO_OK,
           handle, nullptr);
    alouetteMicroDestroy(handle);
  }
  {
    // T-feedback: an effective increment that underflows to zero is refused,
    // never silently accepted.
    alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
    config.clock_scale = kUnderflowClockScale;
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the underflow-fixture create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.temperature = kTRef;
    macro.dt = kUnderflowDt;
    expect("T-feedback underflow",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL,
           handle, "underflow");
    macro.dt = 1.0;
    expect("T-feedback valid state after the underflow refusal",
           alouetteMicroSetMacroState(handle, &macro), AL_MICRO_OK, handle,
           nullptr);
    expect("T-feedback advance after the underflow refusal",
           alouetteMicroAdvance(handle), AL_MICRO_OK, handle, nullptr);
    alouetteMicroDestroy(handle);
  }
}

/**
 * \brief The tau readback: the ACTUAL solver clock, exact under T0, equal to
 *        an independently transcribed law under T-feedback, and reset by
 *        set_microstructure.
 */
void runTauReadback() {
  {
    alouette_micro_config config = phaseFieldConfig();
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr, std::string("the T0 create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    const std::vector<double> initial =
        std::vector<double>(static_cast<std::size_t>(kN) * kN, 0.0);
    expect("T0 set_microstructure", installState(handle, initial), AL_MICRO_OK,
           handle, nullptr);
    double tau = -1.0;
    expect("tau after set_microstructure", alouetteMicroTau(handle, &tau),
           AL_MICRO_OK, handle, nullptr);
    check(tau == 0.0, "the clock was not reset to 0 by set_microstructure");
    alouette_macro_state macro{};
    macro.dt = kMacroDt;
    expect("T0 state", alouetteMicroSetMacroState(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    expect("T0 advance", alouetteMicroAdvance(handle), AL_MICRO_OK, handle,
           nullptr);
    expect("tau after the advance", alouetteMicroTau(handle, &tau),
           AL_MICRO_OK, handle, nullptr);
    check(tau == kClockScale * kMacroDt,
          "the T0 tau is not exactly clock_scale * dt: got " +
              std::to_string(tau) + ", expected " +
              std::to_string(kClockScale * kMacroDt));
    expect("T0 set_microstructure again", installState(handle, initial),
           AL_MICRO_OK, handle, nullptr);
    expect("tau after the second set_microstructure",
           alouetteMicroTau(handle, &tau), AL_MICRO_OK, handle, nullptr);
    check(tau == 0.0, "the second set_microstructure did not reset the clock");
    alouetteMicroDestroy(handle);
  }
  {
    // T-feedback: tau equals an INDEPENDENTLY transcribed clock law.
    alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
    config.n_sub_max = kSubMaxLoose;
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr,
          std::string("the T-feedback create failed: ") + err);
    if (handle == nullptr) {
      return;
    }
    alouette_macro_state macro{};
    macro.temperature = kRescaleTemperature;
    macro.dt = kFeedbackDt;
    expect("T-feedback state", alouetteMicroSetMacroState(handle, &macro),
           AL_MICRO_OK, handle, nullptr);
    expect("T-feedback advance", alouetteMicroAdvance(handle), AL_MICRO_OK,
           handle, nullptr);
    double tau = -1.0;
    expect("T-feedback tau", alouetteMicroTau(handle, &tau), AL_MICRO_OK,
           handle, nullptr);
    const double rate = std::exp(
        -kArrhenius * (1.0 / kRescaleTemperature - 1.0 / kTRef));
    const double expected = kClockScale * rate * kFeedbackDt;
    check(tau == expected,
          "the T-feedback tau is not clock_scale * r(T) * dt: got " +
              std::to_string(tau) + ", expected " + std::to_string(expected));
    alouetteMicroDestroy(handle);
  }
  {
    // The thermal kind has no micro clock.
    alouette_micro_config config = thermalConfig();
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr, std::string("the thermal create failed: ") + err);
    if (handle != nullptr) {
      double tau = -1.0;
      expect("thermal tau", alouetteMicroTau(handle, &tau), AL_MICRO_ESTATE,
             handle, "thermal kind");
      check(tau == -1.0, "the refused tau readback wrote its output");
      alouetteMicroDestroy(handle);
    }
  }
  {
    // The NULL output is an input refusal (and the handle stays usable).
    alouette_micro_config config = phaseFieldConfig();
    char err[1024] = {0};
    alouette_micro* handle =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(handle != nullptr, std::string("the T0 create failed: ") + err);
    if (handle != nullptr) {
      expect("NULL tau output", alouetteMicroTau(handle, nullptr),
             AL_MICRO_EINVAL, handle, "must not be NULL");
      alouetteMicroDestroy(handle);
    }
  }
}

/**
 * \brief THE ANTI-MIRROR PIN: the property query's field and counts against a
 *        direct M6 call, plus the law rescaling and the case refusal.
 */
void runPropertyPin() {
  const std::vector<double> phi = plantedField();
  const std::size_t cells = static_cast<std::size_t>(kN) * kN;

  // The direct M6 reference: the SAME coexistence pair, the SAME slab, the
  // same map id, the test's own export loop. The test links alouette_core and
  // calls the production map, which is the point: the ABI must go THROUGH it.
  SpectralGrid grid(kN, kN, kTwoPi, kTwoPi);
  PhaseFieldMap map(grid, selfComm(), kC1, kC2);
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
  const Field<double> direct = map.scalarProperty(
      geometry, scalar_map, kLambda1Ref, kLambda2Ref);
  std::vector<double> direct_values(cells, 0.0);
  exportField(direct, direct_values.data());

  alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_LAMBDA);
  char err[1024] = {0};
  alouette_micro* handle =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(handle != nullptr,
        std::string("the T-lambda create failed: ") + err);
  if (handle == nullptr) {
    return;
  }
  expect("property fixture set_microstructure", installState(handle, phi),
         AL_MICRO_OK, handle, nullptr);

  // No accepted macro state: the query has no temperature to evaluate at.
  {
    std::vector<double> data(cells, 0.0);
    int dims[3] = {0, 0, 0};
    long long band = 0;
    long long fallback = 0;
    expect("property query without a macro state",
           alouetteMicroPropertyField(handle, data.data(), dims, &band,
                                         &fallback),
           AL_MICRO_ESTATE, handle, "no macro state");
  }

  alouette_macro_state macro{};
  macro.temperature = kAnchorTemperature;
  macro.dt = kMacroDt;
  expect("property fixture state", alouetteMicroSetMacroState(handle, &macro),
         AL_MICRO_OK, handle, nullptr);

  // The query output is NaN-prefilled: a value that survives means the query
  // left part of its buffer unwritten, which is a silent wrong answer.
  std::vector<double> data(cells, std::numeric_limits<double>::quiet_NaN());
  int dims[3] = {0, 0, 0};
  long long band = 0;
  long long fallback = 0;
  expect("property query",
         alouetteMicroPropertyField(handle, data.data(), dims, &band,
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
  gold::record("coupling_abi_v2.bandVoxels", static_cast<double>(band));
  gold::record("coupling_abi_v2.fallbackVoxels",
               static_cast<double>(fallback));

  // A second query at a DIFFERENT in-interval temperature returns the rescaled
  // law: the ABI evaluates lambda_i(T) itself, from ITS accepted temperature.
  macro.temperature = kRescaleTemperature;
  expect("property rescale state",
         alouetteMicroSetMacroState(handle, &macro), AL_MICRO_OK, handle,
         nullptr);
  std::vector<double> rescaled(cells, 0.0);
  int rescaled_dims[3] = {0, 0, 0};
  long long rescaled_band = 0;
  long long rescaled_fallback = 0;
  expect("property rescale query",
         alouetteMicroPropertyField(handle, rescaled.data(), rescaled_dims,
                                       &rescaled_band, &rescaled_fallback),
         AL_MICRO_OK, handle, nullptr);
  const double lambda_1_2 =
      kLambda1Ref * std::exp(-kB1 * (kRescaleTemperature - kTRef) / kTRef);
  const double lambda_2_2 =
      kLambda2Ref * std::exp(-kB2 * (kRescaleTemperature - kTRef) / kTRef);
  const Field<double> direct_rescaled = map.scalarProperty(
      geometry, scalar_map, lambda_1_2, lambda_2_2);
  std::vector<double> direct_rescaled_values(cells, 0.0);
  exportField(direct_rescaled, direct_rescaled_values.data());
  check(std::memcmp(rescaled.data(), data.data(), cells * sizeof(double)) != 0,
        "the second query at another temperature returned the FIRST law's "
        "field: the rescaling is not wired");
  g_failures += gold::checkLe(
      "coupling_abi_v2.law_rescale_rel",
      maxRelativeDifference(rescaled.data(), direct_rescaled_values.data(),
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
           alouetteMicroPropertyField(handle, nullptr, scratch_dims,
                                         &scratch_band, &scratch_fallback),
           AL_MICRO_EINVAL, handle, "must not be NULL");
    expect("property query with NULL counts",
           alouetteMicroPropertyField(handle, scratch.data(), scratch_dims,
                                         nullptr, nullptr),
           AL_MICRO_EINVAL, handle, "must not be NULL");
    double tau = -1.0;
    expect("usable after the NULL refusals", alouetteMicroTau(handle, &tau),
           AL_MICRO_OK, handle, nullptr);
  }
  alouetteMicroDestroy(handle);

  // A T0 handle refuses the query and names its case: the SLOTH-side threshold
  // path and the T0 fingerprint stay THE T0 mechanism.
  {
    alouette_micro_config t0 = phaseFieldConfig();
    alouette_micro* t0_handle =
        alouetteMicroCreate(&t0, selfComm(), err, sizeof err);
    check(t0_handle != nullptr,
          std::string("the T0 create failed: ") + err);
    if (t0_handle != nullptr) {
      std::vector<double> scratch(cells, 0.0);
      int scratch_dims[3] = {0, 0, 0};
      long long scratch_band = 0;
      long long scratch_fallback = 0;
      expect("property query on a T0 handle",
             alouetteMicroPropertyField(t0_handle, scratch.data(),
                                           scratch_dims, &scratch_band,
                                           &scratch_fallback),
             AL_MICRO_ESTATE, t0_handle, "AL_MICRO_CASE_T0");
      alouetteMicroDestroy(t0_handle);
    }
  }
}

/**
 * \brief PIN 1: an ACCEPTED advance takes the EFFECTIVE substep count,
 *        `max(n_sub, ceil(Delta_tau / h_tau_max))`.
 *
 * The pair differs only in HOW the count of 5 is reached: the capped handle
 * has `n_sub = 1` and an `h_tau_max` that splits `Delta_tau` into 4.5
 * substeps (ceil -> 5), the floored handle has `n_sub = 5` and a cap that
 * cannot bind (the floor -> 5). Same installed state, same accepted macro
 * state, one advance each: the fields must be BIT-IDENTICAL and both clocks
 * exactly `Delta_tau`. A regression that passed `config.n_sub` to
 * `setSubsteps` would make the capped handle take ONE substep of
 * `Delta_tau`, and the stabilized update is first order in the substep, so
 * the two fields would differ.
 *
 * The single-substep handle is the TEETH WITNESS: `n_sub = 1` and an
 * unbinding cap, so it takes its one substep. Bit-identity alone would also
 * hold for a pair that both ignored the cap; the capped handle must DIFFER
 * from the single-substep one, and that is asserted.
 */
void runEffectiveSubsteps() {
  const double delta_tau = feedbackIncrement(
      kRescaleTemperature, kMacroDt, kClockScale);

  alouette_micro_config capped = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  capped.n_sub = kSubstepFloor;
  capped.h_tau_max = delta_tau / kSubstepRatio;
  capped.n_sub_max = kSubMaxLoose;

  alouette_micro_config floored = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  floored.n_sub = kSubstepEquivalent;
  floored.h_tau_max = kUnbindingHtauMax;
  floored.n_sub_max = kSubMaxLoose;

  alouette_micro_config single = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  single.n_sub = kSubstepFloor;
  single.h_tau_max = kUnbindingHtauMax;
  single.n_sub_max = kSubMaxLoose;

  alouette_micro* capped_handle =
      createHandle(capped, "the capped-substep create failed");
  alouette_micro* floored_handle =
      createHandle(floored, "the floored-substep create failed");
  alouette_micro* single_handle =
      createHandle(single, "the single-substep create failed");
  if (capped_handle == nullptr || floored_handle == nullptr ||
      single_handle == nullptr) {
    alouetteMicroDestroy(capped_handle);
    alouetteMicroDestroy(floored_handle);
    alouetteMicroDestroy(single_handle);
    return;
  }

  const std::size_t cells = static_cast<std::size_t>(kN) * kN;
  const std::vector<double> initial = plantedField();
  expect("capped install", installState(capped_handle, initial), AL_MICRO_OK,
         capped_handle, nullptr);
  expect("floored install", installState(floored_handle, initial),
         AL_MICRO_OK, floored_handle, nullptr);
  expect("single install", installState(single_handle, initial), AL_MICRO_OK,
         single_handle, nullptr);

  // The precondition of the comparison: the two handles START identical.
  int capped_dims[3] = {0, 0, 0};
  int floored_dims[3] = {0, 0, 0};
  int single_dims[3] = {0, 0, 0};
  std::vector<double> capped_field(cells, 0.0);
  std::vector<double> floored_field(cells, 0.0);
  std::vector<double> single_field(cells, 0.0);
  readU0(capped_handle, capped_field.data(), capped_dims);
  readU0(floored_handle, floored_field.data(), floored_dims);
  check(std::memcmp(capped_field.data(), floored_field.data(),
                    cells * sizeof(double)) == 0,
        "the two substep fixtures did not start from the same state");

  const double temperature = kRescaleTemperature;
  acceptState(capped_handle, temperature, 0.0, kMacroDt);
  acceptState(floored_handle, temperature, 0.0, kMacroDt);
  acceptState(single_handle, temperature, 0.0, kMacroDt);
  expect("capped advance", alouetteMicroAdvance(capped_handle), AL_MICRO_OK,
         capped_handle, nullptr);
  expect("floored advance", alouetteMicroAdvance(floored_handle),
         AL_MICRO_OK, floored_handle, nullptr);
  expect("single advance", alouetteMicroAdvance(single_handle), AL_MICRO_OK,
         single_handle, nullptr);

  readU0(capped_handle, capped_field.data(), capped_dims);
  readU0(floored_handle, floored_field.data(), floored_dims);
  readU0(single_handle, single_field.data(), single_dims);
  check(std::memcmp(capped_field.data(), floored_field.data(),
                    cells * sizeof(double)) == 0,
        "the advance differs between n_sub_effective = 5 reached by ceil and "
        "by the n_sub floor: the advance is not using the effective substep "
        "count");
  check(std::memcmp(capped_field.data(), single_field.data(),
                    cells * sizeof(double)) != 0,
        "a one-substep advance produced the five-substep field: the fixture "
        "cannot see the substep count (no teeth)");
  check(capped_dims[0] == 1 && capped_dims[1] == kN && capped_dims[2] == kN,
        "field(u0) reported a shape other than {nz, ny, nx}");

  const double capped_tau = readTau(capped_handle);
  const double floored_tau = readTau(floored_handle);
  check(capped_tau == floored_tau,
        "the two handles' clocks differ after the same effective advance: " +
            std::to_string(capped_tau) + " vs " + std::to_string(floored_tau));
  check(capped_tau == delta_tau,
        "the micro clock is not clock_scale * r(T) * dt: got " +
            std::to_string(capped_tau) + ", expected " +
            std::to_string(delta_tau));
  gold::record("coupling_abi_v2.tau_effective_substeps", capped_tau);

  alouetteMicroDestroy(capped_handle);
  alouetteMicroDestroy(floored_handle);
  alouetteMicroDestroy(single_handle);
}

/**
 * \brief PIN 2: a non-representable substep ceiling is refused at
 *        set_macro_state, transactionally.
 *
 * `h_tau_max = 1e-300` is finite and positive, so create accepts it; a 2 s
 * macro step then gives `Delta_tau ~ 0.35` and a ceiling of ~3.5e299, above
 * LLONG_MAX. `effectiveSubsteps` returns 0 and the call must refuse naming
 * what is not representable. The refusal stores NO state: the next advance is
 * the v1 "no macro state" refusal, and the handle stays usable.
 *
 * The state accepted afterwards is `dt = 1e-297` s, not a 0.1 s step. A cap
 * small enough to make the 2 s ceiling unrepresentable makes the 0.1 s ceiling
 * ~1.7e298, which is unrepresentable as well, so this handle can only ever
 * accept `Delta_tau <= h_tau_max * n_sub_max = 1e-297`. The transactionality
 * is the pin, not the particular valid step.
 */
void runSubstepOverflowRefusal() {
  alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  config.h_tau_max = kTinyHtauMax;
  config.n_sub_max = kSubMaxLoose;
  alouette_micro* handle =
      createHandle(config, "the non-representable-ceiling create failed");
  if (handle == nullptr) {
    return;
  }

  alouette_macro_state macro{};
  macro.temperature = kRescaleTemperature;
  macro.dt = kMacroDt;
  expect("non-representable substep ceiling",
         alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL, handle,
         "representable");
  expectNoMacroState(handle, "advance after the ceiling refusal");

  // The transaction is complete: a state this configuration CAN accept is
  // accepted and advances (see the doc comment for why not 0.1 s).
  acceptState(handle, kRescaleTemperature, 0.0, kTinyAcceptedDt);
  expect("advance after the accepted tiny step", alouetteMicroAdvance(handle),
         AL_MICRO_OK, handle, nullptr);
  const double expected =
      feedbackIncrement(kRescaleTemperature, kTinyAcceptedDt, kClockScale);
  const double tau = readTau(handle);
  check(tau == expected,
        "the tiny-step clock is not clock_scale * r(T) * dt: got " +
            std::to_string(tau) + ", expected " + std::to_string(expected));
  alouetteMicroDestroy(handle);
}

/**
 * \brief PIN 3: an effective increment that overflows to +inf is refused at
 *        set_macro_state, transactionally.
 *
 * `dt = 1e308` is finite and positive, so it passes the common validation;
 * with `clock_scale = 4` and `r(550) = 0.695` the increment
 * `4 * 0.695 * 1e308` is +inf, and the call must refuse with the increment's
 * "not positive and finite" message. (clock_scale 0.25 cannot overflow with
 * ANY finite dt: its largest product is `0.4448 * DBL_MAX`. Lifting the scale
 * is what makes the branch reachable, and it changes nothing else about the
 * fixture.) The refusal stores no state, and the handle stays usable.
 */
void runInfiniteIncrementRefusal() {
  alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  config.clock_scale = kOverflowClockScale;
  config.n_sub_max = kSubMaxLoose;
  alouette_micro* handle =
      createHandle(config, "the +inf-increment create failed");
  if (handle == nullptr) {
    return;
  }

  alouette_macro_state macro{};
  macro.temperature = kRescaleTemperature;
  macro.dt = kOverflowDt;
  expect("+inf effective increment",
         alouetteMicroSetMacroState(handle, &macro), AL_MICRO_EINVAL, handle,
         "not positive and finite");
  expectNoMacroState(handle, "advance after the +inf refusal");

  acceptState(handle, kRescaleTemperature, 0.0, kPostOverflowDt);
  expect("advance after the +inf refusal", alouetteMicroAdvance(handle),
         AL_MICRO_OK, handle, nullptr);
  const double expected =
      feedbackIncrement(kRescaleTemperature, kPostOverflowDt,
                         kOverflowClockScale);
  const double tau = readTau(handle);
  check(tau == expected,
        "the post-refusal clock is not clock_scale * r(T) * dt: got " +
            std::to_string(tau) + ", expected " + std::to_string(expected));
  alouetteMicroDestroy(handle);
}

/**
 * \brief PIN 4: the T-feedback and T-lambda property queries are the SAME map.
 *
 * The S3b manager resolves lambda* through exactly this query on a case-3
 * handle, so the clock configuration (A, h_tau_max, n_sub_max) must not leak
 * into the property map. Two handles with the same law tail, map and installed
 * state, one per case, accept the same macro state: the returned fields and
 * the band/fallback counts must be bit-identical.
 */
void runPropertyCaseInvariance() {
  const std::vector<double> phi = plantedField();
  const std::size_t cells = static_cast<std::size_t>(kN) * kN;

  alouette_micro* feedback_handle = createHandle(
      temperatureConfig(AL_MICRO_CASE_T_FEEDBACK),
      "the case-invariance T-feedback create failed");
  alouette_micro* lambda_handle =
      createHandle(temperatureConfig(AL_MICRO_CASE_T_LAMBDA),
                    "the case-invariance T-lambda create failed");
  if (feedback_handle == nullptr || lambda_handle == nullptr) {
    alouetteMicroDestroy(feedback_handle);
    alouetteMicroDestroy(lambda_handle);
    return;
  }

  expect("case-invariance feedback install",
         installState(feedback_handle, phi), AL_MICRO_OK, feedback_handle,
         nullptr);
  expect("case-invariance T-lambda install", installState(lambda_handle, phi),
         AL_MICRO_OK, lambda_handle, nullptr);
  acceptState(feedback_handle, kAnchorTemperature, 0.0, kPropertyDt);
  acceptState(lambda_handle, kAnchorTemperature, 0.0, kPropertyDt);

  std::vector<double> feedback_data(
      cells, std::numeric_limits<double>::quiet_NaN());
  std::vector<double> lambda_data(
      cells, std::numeric_limits<double>::quiet_NaN());
  int feedback_dims[3] = {0, 0, 0};
  int lambda_dims[3] = {0, 0, 0};
  long long feedback_band = 0;
  long long feedback_fallback = 0;
  long long lambda_band = 0;
  long long lambda_fallback = 0;
  expect("case-invariance feedback query",
         alouetteMicroPropertyField(feedback_handle, feedback_data.data(),
                                       feedback_dims, &feedback_band,
                                       &feedback_fallback),
         AL_MICRO_OK, feedback_handle, nullptr);
  expect("case-invariance T-lambda query",
         alouetteMicroPropertyField(lambda_handle, lambda_data.data(),
                                       lambda_dims, &lambda_band,
                                       &lambda_fallback),
         AL_MICRO_OK, lambda_handle, nullptr);

  check(feedback_band > 0,
        "the case-invariance fixture has no band voxel: the comparison is "
        "vacuous");
  bool all_finite = true;
  for (const double value : feedback_data) {
    if (!std::isfinite(value)) {
      all_finite = false;
    }
  }
  for (const double value : lambda_data) {
    if (!std::isfinite(value)) {
      all_finite = false;
    }
  }
  check(all_finite,
        "a case-invariance query left a non-finite value in its output");
  check(feedback_dims[0] == lambda_dims[0] &&
            feedback_dims[1] == lambda_dims[1] &&
            feedback_dims[2] == lambda_dims[2],
        "the two cases reported different property-field shapes");
  check(std::memcmp(feedback_data.data(), lambda_data.data(),
                    cells * sizeof(double)) == 0,
        "the T-feedback and T-lambda property fields differ: the clock "
        "configuration leaked into the property map");
  check(feedback_band == lambda_band,
        "the band count moved between the two cases: " +
            std::to_string(feedback_band) + " vs " +
            std::to_string(lambda_band));
  check(feedback_fallback == lambda_fallback,
        "the fallback count moved between the two cases: " +
            std::to_string(feedback_fallback) + " vs " +
            std::to_string(lambda_fallback));
  gold::record("coupling_abi_v2.property_case_band",
               static_cast<double>(feedback_band));

  alouetteMicroDestroy(feedback_handle);
  alouetteMicroDestroy(lambda_handle);
}

/**
 * \brief PIN 5: the checkpoint carries the micro clock, round trip exact.
 *
 * Three accepted T-feedback advances from micro time 0 accumulate
 * `3 * Delta_tau`; the save/load pair must restore the ACTUAL clock and the
 * state byte for byte. `alouetteMicroTau` returns the solver's stored time,
 * and the solver checkpoint carries it, so a loader that reset the clock (or
 * a checkpoint that dropped it) is exactly the defect this pins.
 */
void runCheckpointTauRoundTrip() {
  alouette_micro_config config = temperatureConfig(AL_MICRO_CASE_T_FEEDBACK);
  config.n_sub_max = kSubMaxLoose;
  alouette_micro* handle =
      createHandle(config, "the tau round-trip create failed");
  if (handle == nullptr) {
    return;
  }
  const std::vector<double> initial = plantedField();
  expect("tau round-trip install", installState(handle, initial), AL_MICRO_OK,
         handle, nullptr);

  const double increment =
      feedbackIncrement(kRescaleTemperature, kMacroDt, kClockScale);
  for (int step = 0; step < kFeedbackAdvances; ++step) {
    // The macro clock advances with the step (0, 2, 4 s); the micro clock is
    // the one under test.
    acceptState(handle, kRescaleTemperature,
                 static_cast<double>(step) * kMacroDt, kMacroDt);
    expect("tau round-trip advance", alouetteMicroAdvance(handle),
           AL_MICRO_OK, handle, nullptr);
    const double tau = readTau(handle);
    const double expected = static_cast<double>(step + 1) * increment;
    check(tau == expected,
          "the clock after advance " + std::to_string(step + 1) +
              " is not the accumulated Delta_tau: got " + std::to_string(tau) +
              ", expected " + std::to_string(expected));
  }
  const double pre_save_tau = readTau(handle);

  const std::size_t cells = static_cast<std::size_t>(kN) * kN;
  std::vector<double> pre_save(cells, 0.0);
  int pre_save_dims[3] = {0, 0, 0};
  readU0(handle, pre_save.data(), pre_save_dims);
  check(std::memcmp(pre_save.data(), initial.data(), cells * sizeof(double)) !=
            0,
        "the three advances left the state unchanged: the checkpoint round "
        "trip would be vacuous");

  // /tmp/opencode is the session's writable temp root; mkdir is defensive for
  // a clean machine (the expected EEXIST is deliberately ignored).
  ::mkdir(kScratchDirectory, 0700);
  char path[256] = {0};
  scratchCheckpointPath(path, sizeof path);
  expect("tau round-trip save", alouetteMicroSave(handle, path), AL_MICRO_OK,
         handle, nullptr);

  alouette_micro* restored =
      createHandle(config, "the tau round-trip restore create failed");
  if (restored != nullptr) {
    expect("tau round-trip load", alouetteMicroLoad(restored, path),
           AL_MICRO_OK, restored, nullptr);
    const double restored_tau = readTau(restored);
    check(restored_tau == pre_save_tau,
          "the checkpoint round trip changed the micro clock: got " +
              std::to_string(restored_tau) + ", expected " +
              std::to_string(pre_save_tau));
    std::vector<double> restored_field(cells, 0.0);
    int restored_dims[3] = {0, 0, 0};
    readU0(restored, restored_field.data(), restored_dims);
    check(std::memcmp(restored_field.data(), pre_save.data(),
                      cells * sizeof(double)) == 0,
          "the checkpoint round trip changed the state");
    check(restored_dims[0] == pre_save_dims[0] &&
              restored_dims[1] == pre_save_dims[1] &&
              restored_dims[2] == pre_save_dims[2],
          "the checkpoint round trip changed the field shape");
    alouetteMicroDestroy(restored);
  }

  const int removed = std::remove(path);
  check(removed == 0, "the scratch checkpoint was not removed: " +
                          std::string(path));
  gold::record("coupling_abi_v2.tau_three_feedback_advances", pre_save_tau);
  alouetteMicroDestroy(handle);
}

/**
 * \brief PIN 7: the T-lambda clock ignores the temperature.
 *
 * Two accepted advances of the same `dt` at two different temperatures must
 * add the SAME increment: case 2 applies `T` to the phase laws only, and the
 * v1 expression `Delta_tau = clock_scale * dt` is unchanged. The SLOTH-side
 * checks assert this through the manager; this is the ALOUETTE-side pin.
 */
void runTLambdaClockInvariance() {
  alouette_micro* handle =
      createHandle(temperatureConfig(AL_MICRO_CASE_T_LAMBDA),
                    "the T-lambda clock create failed");
  if (handle == nullptr) {
    return;
  }
  const std::vector<double> initial = plantedField();
  expect("T-lambda clock install", installState(handle, initial), AL_MICRO_OK,
         handle, nullptr);

  const double expected_step = kClockScale * kMacroDt;
  acceptState(handle, kRescaleTemperature, 0.0, kMacroDt);
  expect("T-lambda cold advance", alouetteMicroAdvance(handle), AL_MICRO_OK,
         handle, nullptr);
  const double cold_tau = readTau(handle);
  check(cold_tau == expected_step,
        "the T-lambda clock after one advance is not clock_scale * dt: got " +
            std::to_string(cold_tau) + ", expected " +
            std::to_string(expected_step));

  acceptState(handle, kWarmTemperature, kMacroDt, kMacroDt);
  expect("T-lambda warm advance", alouetteMicroAdvance(handle), AL_MICRO_OK,
         handle, nullptr);
  const double warm_tau = readTau(handle);
  check(warm_tau - cold_tau == expected_step,
        "the per-advance increment moved with the temperature: case 2 must "
        "ignore T for the clock (cold " +
            std::to_string(cold_tau) + ", warm " + std::to_string(warm_tau) +
            ")");
  check(warm_tau == 2.0 * expected_step,
        "the two T-lambda advances did not accumulate 2 * clock_scale * dt: "
        "got " +
            std::to_string(warm_tau) + ", expected " +
            std::to_string(2.0 * expected_step));
  gold::record("coupling_abi_v2.tau_lambda_step", cold_tau);
  alouetteMicroDestroy(handle);
}

/**
 * \brief Terminal handles short-circuit before pointer/kind checks and
 *        preserve the root-cause `last_error`.
 *
 * Regression check for the check ordering across all handle-taking entry
 * points: once a handle becomes terminal (here via FissionGas's Q = 0 guard),
 * passing NULL pointers or calling wrong-kind queries must return
 * `AL_MICRO_ESTATE` without overwriting `last_error`.
 */
void runTerminalPreservesLastError() {
  alouette_micro_config config = phaseFieldConfig();
  config.model = "fission_gas";
  config.phases = 2;
  config.coexistence[0] = 0.0;
  config.coexistence[1] = 1.0;
  config.clock_scale = 1e-6;
  alouette_micro* handle =
      createHandle(config, "the terminal-check fission_gas create failed");
  if (handle == nullptr) {
    return;
  }

  acceptState(handle, 0.0, 0.0, 1.0);
  expect("Q = 0 advance marks handle terminal", alouetteMicroAdvance(handle),
         AL_MICRO_ESTATE, handle, "fission-gas");
  const std::string root_cause = lastErrorOf(handle);
  check(!root_cause.empty(),
        "the terminal fission_gas refusal left an empty last_error");

  auto check_terminal_call = [&](const char* label, int code) {
    check(code == AL_MICRO_ESTATE,
          std::string(label) + ": expected AL_MICRO_ESTATE (" +
              std::to_string(AL_MICRO_ESTATE) + "), got " +
              std::to_string(code));
    check(lastErrorOf(handle) == root_cause,
          std::string(label) +
              ": terminal call overwrote root-cause last_error (got '" +
              lastErrorOf(handle) + "', expected '" + root_cause + "')");
  };

  check_terminal_call("terminal set_macro_state(nullptr)",
                      alouetteMicroSetMacroState(handle, nullptr));
  check_terminal_call(
      "terminal set_microstructure(nullptr)",
      alouetteMicroSetMicrostructure(handle, nullptr, 0, nullptr));
  check_terminal_call("terminal tau(nullptr)",
                      alouetteMicroTau(handle, nullptr));
  check_terminal_call("terminal field(nullptr)",
                      alouetteMicroField(handle, nullptr, nullptr, nullptr));
  check_terminal_call("terminal property_field(nullptr)",
                      alouetteMicroPropertyField(handle, nullptr, nullptr,
                                                    nullptr, nullptr));
  check_terminal_call("terminal exchange(nullptr)",
                      alouetteMicroExchange(handle, nullptr));
  check_terminal_call("terminal save(nullptr)",
                      alouetteMicroSave(handle, nullptr));
  check_terminal_call("terminal load(nullptr)",
                      alouetteMicroLoad(handle, nullptr));
  check_terminal_call("terminal solve()", alouetteMicroSolve(handle));
  check_terminal_call("terminal effective(nullptr)",
                      alouetteMicroEffective(handle, nullptr));
  check_terminal_call("terminal flux(nullptr)",
                      alouetteMicroFlux(handle, nullptr));
  check_terminal_call("terminal advance()", alouetteMicroAdvance(handle));

  alouetteMicroDestroy(handle);
}

}  // namespace

/**
 * \brief Test entry point: the ordered host lifecycle around the v2 surface.
 * \return 0 when every check passed, non-zero otherwise.
 */
int main() {
  // The HOST owns MPI: up before alouetteMicroInit, down after finalize.
  MPI_Init(nullptr, nullptr);

  static_assert(ALOUETTE_MICRO_ABI_VERSION == 2,
                "this check pins ABI version 2; a bump needs a new check");
  check(std::string(alouetteMicroVersion()) == "alouette-micro/2",
        std::string("the version string is not the ABI integer's: ") +
            alouetteMicroVersion());

  check(alouetteMicroInit() == AL_MICRO_OK,
        "alouetteMicroInit failed on a live MPI");

  runSelectorMatrix();
  runLawMatrix();
  runZeroArrhenius();
  runMacroStateMatrix();
  runTauReadback();
  runPropertyPin();
  runEffectiveSubsteps();
  runSubstepOverflowRefusal();
  runInfiniteIncrementRefusal();
  runPropertyCaseInvariance();
  runCheckpointTauRoundTrip();
  runTLambdaClockInvariance();
  runTerminalPreservesLastError();

  check(alouetteMicroFinalize() == AL_MICRO_OK,
        "finalize with no live handles failed");
  MPI_Finalize();

  if (g_failures == 0) {
    std::printf(
        "PASS: the ABI v2 contract (case matrix, law/interval refusals, "
        "macro-state checking, tau readback, the anti-mirror property pin, the "
        "case-3 substep/clock hardening pins)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: the ABI v2 contract (%d checks)\n", g_failures);
  return 1;
}
