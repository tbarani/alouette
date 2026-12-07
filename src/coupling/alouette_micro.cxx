// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file alouette_micro.cxx
 * \brief The S0 implementation of the C ABI declared in alouette_micro.h: one
 *        opaque handle per material point, no C++ type and no exception across
 *        the seam.
 * \author Tommaso Barani
 */
#include "alouette/coupling/alouette_micro.h"

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "../core/MpiComm.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/homogenization/composite/PhaseFieldMap.h"
#include "alouette/homogenization/thermal/ThermalCell.h"
#include "alouette/models/FissionGas.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"

#include "free_energy_registry.h"

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/**
 * \brief The thermal cell solve's iteration budget.
 *
 * The M4 checks measure convergence in a few hundred iterations at contrast
 * 1e4 (297 for the recorded case); 2000 is the same headroom the m4 entries
 * use. A cell that exhausts it is reported as a failed solve, never as a
 * converged one.
 */
constexpr int kThermalSolveMaxIter = 2000;
/**
 * \brief The thermal cell solve's convergence tolerance on Willot's eta_1.
 *
 * The M4 checks' tolerance. The stopping monitor is dimensionless, so the value
 * does not depend on the conductivity's units.
 */
constexpr double kThermalSolveEtaTol = 1e-10;
/**
 * \brief The seeded perturbation, as a fraction of the coexistence half-range.
 *
 * 5 % of (c2 - c1)/2. Small enough that a model starts near its well pair and
 * large enough that the Cahn-Hilliard nonlinearity is not identically zero.
 */
constexpr double kSeedAmplitudeFraction = 0.05;
/**
 * \brief The solver's construction-time dt placeholder.
 *
 * The solver's constructor refuses a non-positive dt, and the S0 handle has no
 * macro step before the first `set_macro_state`. Every `advance` overwrites
 * this through `set_dt`, so the value is never used to integrate anything.
 */
constexpr double kInitialPhaseFieldDt = 1.0;
/// 2^53, the divisor that maps 53 random bits onto [0, 1).
constexpr double kTwoPow53 = 9007199254740992.0;

/// The full-interval law check's temperature set: {t_min, t_ref, t_max}.
constexpr int kLawIntervalPoints = 3;
/// The r(T) endpoint set: {t_min, t_max}. r is a smooth exponential with no
/// interior extremum, so its ends bound the interval (the amendment's rule).
constexpr int kFeedbackIntervalPoints = 2;
/// The property-map ids' inclusive range, in the ABI's own constants.
constexpr int kMapIdMin = AL_MICRO_MAP_THRESHOLD;
constexpr int kMapIdMax = AL_MICRO_MAP_VOIGT_MIXTURE;

/// The runtime has never been initialised through this surface.
constexpr int kStateNever = 0;
/// `alouette_micro_init` succeeded and `finalize` has not torn the runtime down.
constexpr int kStateLive = 1;
/// `alouette_micro_finalize` tore the runtime down (or was called with none up).
constexpr int kStateFinalized = 2;

/// The ABI's process-wide state. One process, one runtime: no locking is
/// provided because the surface is single-threaded by contract (one macro
/// rank per process).
int g_state = kStateNever;
/// The number of live handles; `finalize` refuses while it is non-zero.
int g_live_handles = 0;

}  // namespace

/**
 * \brief The opaque handle: one material point's configuration, objects and
 *        recorded refusal.
 *
 * Opaque in the public header by construction; the members are documented here
 * because the state machine they encode IS the ABI's semantics. The definition
 * must be at GLOBAL scope: the header declares
 * `typedef struct alouette_micro alouette_micro;` there, and a same-named
 * struct inside an anonymous namespace is a different type (a compile error,
 * measured), not an internal definition of the declared one.
 */
struct alouette_micro {
  /// The copied configuration. The borrowed `model`/`parameters` pointers are
  /// cleared after the copies below, so the stored config never dangles.
  alouette_micro_config config{};
  /// The copied model name (the config's pointer is never retained).
  std::string model_name;
  /// The copied parameter array (the config's pointer is never retained).
  std::vector<double> parameters;
  /// The resolved communicator (S0 handles are serial: MPI_COMM_SELF).
  void* mpi_comm{nullptr};
  /// True after a failed advance/solve or an internal failure; no further use.
  bool terminal{false};
  /// True once `set_macro_state` stored a validated state.
  bool has_macro{false};
  /// The stored macro state (zero until `set_macro_state` accepts one).
  alouette_macro_state macro{};
  /// The phase-field model (owned; declared before the solver that borrows it).
  std::unique_ptr<alouette::Model> model;
  /// The phase-field solver.
  std::unique_ptr<alouette::StabilizedSemiImplicit> solver;
  /// The thermal cell.
  std::unique_ptr<alouette::homogenization::thermal::ThermalCell> cell;
  /// The M6 property map, owned. Constructed LAZILY at the FIRST
  /// alouette_micro_property_field call: a T0 handle never pays for a second
  /// FFT backend, and the map's construction is the query's precondition, not
  /// the handle's.
  std::unique_ptr<alouette::homogenization::composite::PhaseFieldMap>
      property_map;
  /// The thermal cell's dimensionality: 2 for a 2D cell, 3 for a 3D one.
  int d{0};
  /// True after a completed solve sweep; `effective`/`flux` require it.
  bool has_solution{false};
  /// The cached effective conductivity, row-major with stride 3 (`i * 3 + j`).
  double lambda_star[9]{};
  /// The last recorded refusal message (the first failure is preserved).
  std::string last_error;
  /// Static fallback message used when recording `last_error` runs out of memory.
  const char* fallback_last_error{nullptr};
};

namespace {

/**
 * \brief Copy a C-string message into a caller's fixed-size buffer,
 *        NUL-terminated.
 * \param out    The caller's buffer, or NULL.
 * \param length Capacity in bytes; a non-positive value writes nothing.
 * \param text   The message to copy (truncated to `length - 1` bytes), or NULL.
 */
void write_c_string(char* out, int length, const char* text) noexcept {
  if (out == nullptr || length <= 0) {
    return;
  }
  if (text == nullptr) {
    out[0] = '\0';
    return;
  }
  const std::size_t capacity = static_cast<std::size_t>(length) - 1;
  const std::size_t text_len = std::strlen(text);
  const std::size_t count = (text_len < capacity) ? text_len : capacity;
  if (count > 0) {
    std::memcpy(out, text, count);
  }
  out[count] = '\0';
}

/**
 * \brief Copy a message into a caller's fixed-size buffer, NUL-terminated.
 * \param out    The caller's buffer, or NULL.
 * \param length Capacity in bytes; a non-positive value writes nothing.
 * \param text   The message to copy (truncated to `length - 1` bytes).
 */
void write_c_string(char* out, int length, const std::string& text) noexcept {
  if (out == nullptr || length <= 0) {
    return;
  }
  const std::size_t capacity = static_cast<std::size_t>(length) - 1;
  const std::size_t count = (text.size() < capacity) ? text.size() : capacity;
  if (count > 0) {
    std::memcpy(out, text.data(), count);
  }
  out[count] = '\0';
}

/**
 * \brief Format a double for an error message (full precision, no locale).
 * \param value The value to format.
 * \return The formatted value.
 */
std::string format_double(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return std::string(buffer);
}

/**
 * \brief True for the two temperature cases (T-lambda and T-feedback).
 *
 * The single predicate the case checks are written against: T0 must read
 * none of the new fields, so "is this a temperature case" is asked in one
 * place.
 *
 * \param case_id The AL_MICRO_CASE_* value.
 * \return True for AL_MICRO_CASE_T_LAMBDA and AL_MICRO_CASE_T_FEEDBACK.
 */
bool is_temperature_case(int case_id) {
  return case_id == AL_MICRO_CASE_T_LAMBDA ||
         case_id == AL_MICRO_CASE_T_FEEDBACK;
}

/**
 * \brief The selector's enumerator name, for a refusal message.
 * \param case_id The AL_MICRO_CASE_* value.
 * \return The name; the unset selector is named as such.
 */
std::string case_name(int case_id) {
  switch (case_id) {
    case AL_MICRO_CASE_T0:
      return "AL_MICRO_CASE_T0";
    case AL_MICRO_CASE_T_LAMBDA:
      return "AL_MICRO_CASE_T_LAMBDA";
    case AL_MICRO_CASE_T_FEEDBACK:
      return "AL_MICRO_CASE_T_FEEDBACK";
    default:
      return "AL_MICRO_CASE_UNSET";
  }
}

/**
 * \brief The phase conductivity law
 *        `lambda_i(T) = lambda_i_ref * exp[-b_i (T - t_ref) / t_ref]`.
 *
 * ONE implementation, used by the create-time interval check, by the
 * set_macro_state / advance arithmetic and by the property query. A callable
 * that mirrors a kernel is not the kernel (AGENTS.md): the ABI has exactly one
 * law, and the test compares against its own transcription, never against a
 * second copy inside the library.
 *
 * \param reference   The phase's conductivity at `t_ref` (W/(m K)).
 * \param b           The exponential coefficient.
 * \param t_ref       The reference temperature (K, > 0).
 * \param temperature The temperature (K).
 * \return The conductivity; finiteness and positivity are the caller's
 *         validation.
 */
double law_value(double reference, double b, double t_ref,
                 double temperature) {
  return reference * std::exp(-b * (temperature - t_ref) / t_ref);
}

/**
 * \brief The effective-clock law `r(T) = exp[-A (1/T - 1/t_ref)]`.
 * \param arrhenius_a A = Q/R in kelvin (finite, >= 0).
 * \param t_ref       The reference temperature (K, > 0).
 * \param temperature The macro temperature (K, > 0).
 * \return The rate; finiteness and positivity are the caller's validation.
 */
double clock_rate(double arrhenius_a, double t_ref, double temperature) {
  return std::exp(-arrhenius_a * (1.0 / temperature - 1.0 / t_ref));
}

/**
 * \brief The T-feedback substep count:
 *        `max(n_sub, ceil(Delta_tau / h_tau_max))`.
 *
 * The amendment's policy (section 4): the configured n_sub is the floor, and a
 * large effective increment raises it so the update size stays at or below the
 * declared cap. Called ONLY for T-feedback, the one case whose `h_tau_max` is
 * validated positive.
 *
 * \param config    The configuration (n_sub >= 1, h_tau_max > 0).
 * \param delta_tau The effective increment (validated positive and finite by
 *                  the caller).
 * \return The count, or 0 when the ceiling is not representable as a
 *         `long long` (an overflow the caller reports as a refusal, never a
 *         silently wrapped count).
 */
long long effective_substeps(const alouette_micro_config& config,
                             double delta_tau) {
  const double ceiling = std::ceil(delta_tau / config.h_tau_max);
  const double limit =
      static_cast<double>(std::numeric_limits<long long>::max());
  if (!std::isfinite(ceiling) || !(ceiling >= 0.0) || ceiling >= limit) {
    return 0;
  }
  const long long needed = static_cast<long long>(ceiling);
  const long long configured = static_cast<long long>(config.n_sub);
  return (needed > configured) ? needed : configured;
}

/**
 * \brief Validate the temperature case's own fields (T_LAMBDA / T_FEEDBACK).
 *
 * T0 returns immediately and reads NOTHING: its contract is that the
 * temperature-only fields are neutral and unused, so a zero-initialized tail is
 * valid under T0 and the v1 behavior is untouched. Refusing a stray non-zero
 * value under T0 would be inventing a rule the matrix does not have; reading
 * one would be worse.
 *
 * The law's FULL declared interval is validated at create, as the amendment
 * requires ("validate the full declared law interval before starting"): both
 * laws are smooth exponentials with no interior extremum, so the endpoints
 * bound the interval. A parameter set that only fails part-way through a macro
 * run is a refusal far too late.
 *
 * \param config The configuration (the general fields are already validated).
 * \return The refusal message, or `""` when the case's fields are acceptable.
 */
std::string validate_case_config(const alouette_micro_config& config) {
  const int case_id = config.case_selector;
  if (!is_temperature_case(case_id)) {
    return std::string();
  }
  const std::string prefix = "case " + case_name(case_id) + ": ";
  if (config.kind != AL_MICRO_PHASE_FIELD) {
    return prefix +
           "the temperature cases are phase-field laws: the configuration must "
           "be AL_MICRO_PHASE_FIELD (got kind " +
           std::to_string(config.kind) + ")";
  }
  const std::string model = (config.model != nullptr) ? config.model : "";
  if (model != "spinodal_ch") {
    return prefix +
           "the temperature cases are implemented only for the `spinodal_ch` "
           "model (got '" +
           model +
           "'); every other model, `fission_gas` included, keeps its "
           "isothermal behavior";
  }
  if (!std::isfinite(config.lambda_1_ref) || !(config.lambda_1_ref > 0.0)) {
    return prefix + "lambda_1_ref must be finite and positive (got " +
           format_double(config.lambda_1_ref) + ")";
  }
  if (!std::isfinite(config.lambda_2_ref) || !(config.lambda_2_ref > 0.0)) {
    return prefix + "lambda_2_ref must be finite and positive (got " +
           format_double(config.lambda_2_ref) + ")";
  }
  if (!std::isfinite(config.b_1)) {
    return prefix + "b_1 must be finite (got " + format_double(config.b_1) + ")";
  }
  if (!std::isfinite(config.b_2)) {
    return prefix + "b_2 must be finite (got " + format_double(config.b_2) + ")";
  }
  if (!std::isfinite(config.t_min) || !(config.t_min > 0.0)) {
    return prefix + "t_min must be finite and positive (got " +
           format_double(config.t_min) + ")";
  }
  if (!std::isfinite(config.t_max)) {
    return prefix + "t_max must be finite (got " +
           format_double(config.t_max) + ")";
  }
  if (!(config.t_min < config.t_max)) {
    return prefix + "t_min must be < t_max (got " +
           format_double(config.t_min) + ", " + format_double(config.t_max) +
           ")";
  }
  if (!std::isfinite(config.t_ref)) {
    return prefix + "t_ref must be finite (got " +
           format_double(config.t_ref) + ")";
  }
  if (!(config.t_min < config.t_ref) || !(config.t_ref < config.t_max)) {
    return prefix +
           "t_ref must be strictly inside the declared interval (t_min, t_max) "
           "(got t_min = " +
           format_double(config.t_min) +
           ", t_ref = " + format_double(config.t_ref) +
           ", t_max = " + format_double(config.t_max) + ")";
  }
  if (config.map_id < kMapIdMin || config.map_id > kMapIdMax) {
    return prefix + "map_id must be one of AL_MICRO_MAP_* (" +
           std::to_string(kMapIdMin) + ".." + std::to_string(kMapIdMax) +
           ") (got " + std::to_string(config.map_id) + ")";
  }
  if (case_id == AL_MICRO_CASE_T_LAMBDA) {
    if (config.arrhenius_a != 0.0) {
      return prefix +
             "arrhenius_a is a T_FEEDBACK field: it must be 0 for "
             "AL_MICRO_CASE_T_LAMBDA (temperature never moves the micro clock) "
             "(got " +
             format_double(config.arrhenius_a) + ")";
    }
    if (config.h_tau_max != 0.0) {
      return prefix +
             "h_tau_max is a T_FEEDBACK field: it is not applied by "
             "AL_MICRO_CASE_T_LAMBDA and must be 0 (got " +
             format_double(config.h_tau_max) + ")";
    }
    if (config.n_sub_max != 0) {
      return prefix +
             "n_sub_max is a T_FEEDBACK field: it is not applied by "
             "AL_MICRO_CASE_T_LAMBDA and must be 0 (got " +
             std::to_string(config.n_sub_max) + ")";
    }
  } else {
    if (!std::isfinite(config.arrhenius_a) || config.arrhenius_a < 0.0) {
      return prefix + "arrhenius_a must be finite and >= 0 for "
             "AL_MICRO_CASE_T_FEEDBACK (got " +
             format_double(config.arrhenius_a) + ")";
    }
    if (!std::isfinite(config.h_tau_max) || !(config.h_tau_max > 0.0)) {
      return prefix + "h_tau_max must be finite and positive for "
             "AL_MICRO_CASE_T_FEEDBACK (got " +
             format_double(config.h_tau_max) + ")";
    }
    if (config.n_sub_max < 1) {
      return prefix +
             "n_sub_max is the resource cap and must be >= 1 for "
             "AL_MICRO_CASE_T_FEEDBACK (got " +
             std::to_string(config.n_sub_max) + ")";
    }
  }

  const double interval[kLawIntervalPoints] = {config.t_min, config.t_ref,
                                              config.t_max};
  for (const double temperature : interval) {
    const double lambda_1 =
        law_value(config.lambda_1_ref, config.b_1, config.t_ref, temperature);
    if (!std::isfinite(lambda_1) || !(lambda_1 > 0.0)) {
      return prefix +
             "lambda_1(T) is not finite and positive over the declared "
             "interval (at T = " +
             format_double(temperature) + " it is " + format_double(lambda_1) +
             ")";
    }
    const double lambda_2 =
        law_value(config.lambda_2_ref, config.b_2, config.t_ref, temperature);
    if (!std::isfinite(lambda_2) || !(lambda_2 > 0.0)) {
      return prefix +
             "lambda_2(T) is not finite and positive over the declared "
             "interval (at T = " +
             format_double(temperature) + " it is " + format_double(lambda_2) +
             ")";
    }
  }
  if (case_id == AL_MICRO_CASE_T_FEEDBACK) {
    const double endpoints[kFeedbackIntervalPoints] = {config.t_min,
                                                      config.t_max};
    for (const double temperature : endpoints) {
      const double rate =
          clock_rate(config.arrhenius_a, config.t_ref, temperature);
      if (!std::isfinite(rate) || !(rate > 0.0)) {
        return prefix +
               "r(T) is not finite and positive over the declared interval (at "
               "T = " +
               format_double(temperature) + " it is " + format_double(rate) +
               ")";
      }
    }
  }
  return std::string();
}

/**
 * \brief Record an error message on the handle without throwing.
 *
 * Falls back to a static literal pointer if `std::string` allocation throws.
 *
 * \param handle   The handle, or NULL (the message is then dropped).
 * \param prefix   Optional prefix string, or NULL.
 * \param detail   Optional detail string, or NULL.
 * \param fallback Static literal fallback if allocation fails.
 */
void record_error_noexcept(alouette_micro* handle, const char* prefix,
                           const char* detail,
                           const char* fallback) noexcept {
  if (handle == nullptr) {
    return;
  }
  try {
    std::string message;
    if (prefix != nullptr) {
      message.append(prefix);
    }
    if (detail != nullptr) {
      message.append(detail);
    }
    handle->last_error = std::move(message);
    handle->fallback_last_error = nullptr;
  } catch (...) {
    handle->last_error.clear();
    handle->fallback_last_error =
        (fallback != nullptr) ? fallback : "internal error";
  }
}

/**
 * \brief Record a message on the handle and return a refusal code.
 *
 * The root cause is preserved on a TERMINAL handle: callers short-circuit
 * terminal use before calling this, so a second failure cannot overwrite the
 * message that explains why the handle died.
 *
 * \param handle  The handle, or NULL (the message is then dropped).
 * \param code    The refusal code to return.
 * \param message The message to record.
 * \return `code`.
 */
int refuse(alouette_micro* handle, int code,
           const std::string& message) noexcept {
  if (handle != nullptr) {
    try {
      handle->last_error = message;
      handle->fallback_last_error = nullptr;
    } catch (...) {
      handle->last_error.clear();
      handle->fallback_last_error = "refusal message allocation failed";
    }
  }
  return code;
}

/**
 * \brief Record a static C-string message on the handle without throwing.
 * \param handle  The handle, or NULL (the message is then dropped).
 * \param code    The refusal code to return.
 * \param message The message to record, or NULL.
 * \return `code`.
 */
int refuse(alouette_micro* handle, int code, const char* message) noexcept {
  if (handle != nullptr) {
    try {
      handle->last_error = (message != nullptr) ? message : "";
      handle->fallback_last_error = nullptr;
    } catch (...) {
      handle->last_error.clear();
      handle->fallback_last_error =
          (message != nullptr) ? message : "refusal message allocation failed";
    }
  }
  return code;
}

/**
 * \brief Record an internal failure, mark the handle terminal and return
 *        AL_MICRO_EINTERNAL.
 * \param handle   The handle, or NULL.
 * \param prefix   Optional prefix string, or NULL.
 * \param detail   Optional detail string, or NULL.
 * \param fallback Static literal fallback if allocation fails.
 * \return AL_MICRO_EINTERNAL.
 */
int refuse_internal(alouette_micro* handle, const char* prefix,
                    const char* detail, const char* fallback) noexcept {
  if (handle != nullptr) {
    handle->terminal = true;
    record_error_noexcept(handle, prefix, detail, fallback);
  }
  return AL_MICRO_EINTERNAL;
}

/**
 * \brief Record an internal failure, mark the handle terminal and return
 *        AL_MICRO_EINTERNAL.
 * \param handle  The handle, or NULL.
 * \param message The message to record.
 * \return AL_MICRO_EINTERNAL.
 */
int refuse_internal(alouette_micro* handle,
                    const std::string& message) noexcept {
  if (handle != nullptr) {
    handle->terminal = true;
    try {
      handle->last_error = message;
      handle->fallback_last_error = nullptr;
    } catch (...) {
      handle->last_error.clear();
      handle->fallback_last_error = "internal error (allocation failed)";
    }
  }
  return AL_MICRO_EINTERNAL;
}

/**
 * \brief Record a static internal failure message, mark the handle terminal and
 *        return AL_MICRO_EINTERNAL.
 * \param handle  The handle, or NULL.
 * \param message The static literal message to record.
 * \return AL_MICRO_EINTERNAL.
 */
int refuse_internal(alouette_micro* handle, const char* message) noexcept {
  return refuse_internal(handle, message, nullptr, message);
}

/**
 * \brief The splitmix64 finalizer (Steele, Lea & Flood).
 *
 * A fixed bijection with good avalanche behaviour: every output bit depends on
 * every input bit, so nearby (seed, cell, field) triples do not produce
 * correlated noise.
 *
 * \param state The input state.
 * \return The mixed 64-bit value.
 */
std::uint64_t splitmix64(std::uint64_t state) {
  state += 0x9E3779B97F4A7C15ull;
  state = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9ull;
  state = (state ^ (state >> 27)) * 0x94D049BB133111EBull;
  return state ^ (state >> 31);
}

/**
 * \brief The seeded bits of one (material point, cell, field) triple.
 * \param seed  The material-point identity.
 * \param cell  The GLOBAL cell index, in C order with x fastest.
 * \param field The field's index in the model's layout.
 * \return The mixed bits; identical inputs give identical bits on every rank.
 */
std::uint64_t microstate_bits(std::uint64_t seed, std::uint64_t cell,
                              std::uint64_t field) {
  const std::uint64_t seeded =
      splitmix64(seed + 0x9E3779B97F4A7C15ull * (field + 1));
  return splitmix64(seeded + 0xBF58476D1CE4E5B9ull * (cell + 1));
}

/**
 * \brief Map 64 mixed bits onto [0, 1) with 53 bits of resolution.
 * \param bits The mixed bits.
 * \return A value in [0, 1).
 */
double unit_interval(std::uint64_t bits) {
  return static_cast<double>(bits >> 11) * (1.0 / kTwoPow53);
}

/**
 * \brief Build the spectral grid a configuration describes.
 * \param config The configuration (dimensions and lengths already validated).
 * \return The grid; 2D is a single plane.
 */
alouette::SpectralGrid make_grid(const alouette_micro_config& config) {
  if (config.dim == 2) {
    return alouette::SpectralGrid(config.nx, config.ny, config.lx, config.ly);
  }
  return alouette::SpectralGrid(config.nx, config.ny, config.nz, config.lx,
                                config.ly, config.lz);
}

/**
 * \brief Allocate a field with the configuration's micro-cell shape.
 * \param config The configuration.
 * \param name   The field's diagnostic name.
 * \return The field, sized to this rank's slab (the whole cell for SELF).
 */
alouette::Field<double> make_field(const alouette_micro_config& config,
                                   const char* name) {
  if (config.dim == 2) {
    return alouette::Field<double>(name, config.nx, config.ny);
  }
  return alouette::Field<double>(name, config.nx, config.ny, config.nz);
}

/**
 * \brief Fill a field with one value at every cell.
 * \param field The field to fill (modified in place).
 * \param value The value.
 */
void fill_uniform(alouette::Field<double>& field, double value) {
  for (int k = 0; k < field.extent(2); ++k) {
    for (int j = 0; j < field.extent(1); ++j) {
      for (int i = 0; i < field.extent(0); ++i) {
        field.host(i, j, k) = value;
      }
    }
  }
}

/**
 * \brief Copy a caller's (Nz, Ny, Nx) C-order payload into a field.
 * \param source The caller's values, x fastest.
 * \param field  The destination field (modified in place).
 */
void import_c_order(const double* source, alouette::Field<double>& field) {
  const int nx = field.extent(0);
  const int ny = field.extent(1);
  const int nz = field.extent(2);
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        field.host(i, j, k) =
            source[(static_cast<std::size_t>(k) * ny + j) * nx + i];
      }
    }
  }
}

/**
 * \brief Copy a field out in the ABI's (Nz, Ny, Nx) C order, x fastest.
 * \param field The source field.
 * \param out   The caller's buffer, nz*ny*nx doubles.
 * \param dims  Output: {nz, ny, nx}.
 */
void export_c_order(const alouette::Field<double>& field, double* out,
                    int* dims) {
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
  dims[0] = nz;
  dims[1] = ny;
  dims[2] = nx;
}

/**
 * \brief Validate a configuration, returning the refusal or an empty string.
 *
 * Every check names the field it rejected and the value it saw: an adapter
 * author reads this message, not a stack trace.
 *
 * \param config The configuration to validate.
 * \return The refusal message, or `""` when the configuration is acceptable.
 */
std::string validate_config(const alouette_micro_config& config) {
  if (config.case_selector != AL_MICRO_CASE_T0 &&
      !is_temperature_case(config.case_selector)) {
    if (config.case_selector == AL_MICRO_CASE_UNSET) {
      return "the case selector is AL_MICRO_CASE_UNSET (0): a v2 configuration "
             "must select its case explicitly -- AL_MICRO_CASE_T0 (1) preserves "
             "the v1 behavior, AL_MICRO_CASE_T_LAMBDA (2) and "
             "AL_MICRO_CASE_T_FEEDBACK (3) select the temperature laws";
    }
    return "the case selector must be one of AL_MICRO_CASE_* (got " +
           std::to_string(config.case_selector) + ")";
  }
  if (config.kind != AL_MICRO_THERMAL && config.kind != AL_MICRO_PHASE_FIELD) {
    return "kind must be AL_MICRO_THERMAL or AL_MICRO_PHASE_FIELD (got " +
           std::to_string(config.kind) + ")";
  }
  if (config.dim != 2 && config.dim != 3) {
    return "dim must be 2 or 3 (got " + std::to_string(config.dim) + ")";
  }
  if (config.nx < 1 || config.ny < 1 || config.nz < 1) {
    return "the extents (nx, ny, nz) must be positive (got " +
           std::to_string(config.nx) + ", " + std::to_string(config.ny) +
           ", " + std::to_string(config.nz) + ")";
  }
  if (config.dim == 2 && config.nz != 1) {
    return "dim 2 requires nz == 1 (got nz = " + std::to_string(config.nz) +
           ")";
  }
  if (config.dim == 3 && config.nz < 2) {
    return "dim 3 requires nz >= 2 (got nz = " + std::to_string(config.nz) +
           ")";
  }
  if (!std::isfinite(config.lx) || !(config.lx > 0.0) ||
      !std::isfinite(config.ly) || !(config.ly > 0.0)) {
    return "lx and ly must be positive and finite (got " +
           format_double(config.lx) + ", " + format_double(config.ly) + ")";
  }
  if (config.dim == 3 &&
      (!std::isfinite(config.lz) || !(config.lz > 0.0))) {
    return "lz must be positive and finite for dim 3 (got " +
           format_double(config.lz) + ")";
  }
  if (!std::isfinite(config.clock_scale) || !(config.clock_scale > 0.0)) {
    return "clock_scale must be positive and finite (got " +
           format_double(config.clock_scale) + ")";
  }
  if (config.n_sub < 1) {
    return "n_sub must be >= 1 (got " + std::to_string(config.n_sub) + ")";
  }
  if (!std::isfinite(config.coexistence[0]) ||
      !std::isfinite(config.coexistence[1]) ||
      !(config.coexistence[1] > config.coexistence[0])) {
    return "the coexistence pair must satisfy c2 > c1 with both finite (got "
           "c1 = " +
           format_double(config.coexistence[0]) +
           ", c2 = " + format_double(config.coexistence[1]) +
           "); a zero-initialized config is refused, never defaulted";
  }
  if (config.phases < 0) {
    return "phases must be >= 0 (got " + std::to_string(config.phases) + ")";
  }
  if (config.kind == AL_MICRO_THERMAL) {
    if (config.model != nullptr && config.model[0] != '\0') {
      return "the thermal kind takes no model name (got '" +
             std::string(config.model) + "')";
    }
    if (config.n_parameters != 2 || config.parameters == nullptr) {
      return "AL_MICRO_THERMAL takes exactly 2 parameters {lambda_1, "
             "lambda_2} (got n_parameters = " +
             std::to_string(config.n_parameters) + ")";
    }
    if (!std::isfinite(config.parameters[0]) ||
        !std::isfinite(config.parameters[1]) ||
        !(config.parameters[0] > 0.0) || !(config.parameters[1] > 0.0)) {
      return "lambda_1 and lambda_2 must be finite and positive (got " +
             format_double(config.parameters[0]) + ", " +
             format_double(config.parameters[1]) + ")";
    }
  } else {
    if (config.model == nullptr || config.model[0] == '\0') {
      return "the phase-field kind requires a model name: a free-energy "
             "registry name or `fission_gas`";
    }
    if (config.n_parameters != 0) {
      return "AL_MICRO_PHASE_FIELD takes no parameters in S0 (n_parameters "
             "must be 0; the quantity mapping is S4 scope, refused rather "
             "than ignored)";
    }
    if (std::string(config.model) == "fission_gas") {
      const int max_phases = static_cast<int>(alouette::FissionGas::max_phases);
      if (config.phases < 2 || config.phases > max_phases) {
        return "`fission_gas` requires phases in [2, " +
               std::to_string(max_phases) + "] (got " +
               std::to_string(config.phases) + ")";
      }
    }
  }
  return validate_case_config(config);
}

/**
 * \brief Build the thermal cell from the config's uniform lambda_1.
 * \param handle The handle (its parameters were copied at create).
 * \throws std::exception If the cell construction fails.
 */
void build_thermal(alouette_micro& handle) {
  const alouette_micro_config& config = handle.config;
  alouette::Field<double> lambda =
      make_field(config, "alouette_micro_lambda");
  fill_uniform(lambda, handle.parameters.at(0));
  handle.cell =
      std::make_unique<alouette::homogenization::thermal::ThermalCell>(
          make_grid(config), handle.mpi_comm, lambda);
  handle.d = handle.cell->d();
  if (handle.d != config.dim) {
    throw std::logic_error(
        "the thermal cell's dimensionality does not match the configuration");
  }
}

/**
 * \brief Seed the phase-field state deterministically from the config seed.
 *
 * The order parameters are zero; the conserved fields carry the coexistence
 * mean plus a perturbation of 5 % of the half-range. The cell index is GLOBAL
 * (grid origin plus the local index), so the same material point reproduces
 * the same microstate independently of any decomposition.
 *
 * \param handle The handle (its solver and model must exist).
 */
void seed_phase_field(alouette_micro& handle) {
  const alouette_micro_config& config = handle.config;
  alouette::StabilizedSemiImplicit& solver = *handle.solver;
  const int n_eta = handle.model->n_nonconserved();
  const int n_conserved = handle.model->n_conserved();
  const double mean = 0.5 * (config.coexistence[0] + config.coexistence[1]);
  const double amplitude =
      kSeedAmplitudeFraction * 0.5 *
      (config.coexistence[1] - config.coexistence[0]);
  const alouette::SpectralGrid& grid = solver.grid();
  const int nx = solver.field(0).extent(0);
  const int ny = solver.field(0).extent(1);
  const int nz = solver.field(0).extent(2);
  const std::uint64_t seed = static_cast<std::uint64_t>(config.seed);

  for (int p = 0; p < n_eta; ++p) {
    alouette::Field<double>& field = solver.field(p);
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          field.host(i, j, k) = 0.0;
        }
      }
    }
  }
  for (int s = 0; s < n_conserved; ++s) {
    alouette::Field<double>& field = solver.field(n_eta + s);
    const std::uint64_t field_index =
        static_cast<std::uint64_t>(n_eta + s);
    for (int k = 0; k < nz; ++k) {
      const std::uint64_t gk =
          static_cast<std::uint64_t>(grid.oz0 + k);
      for (int j = 0; j < ny; ++j) {
        const std::uint64_t gj =
            static_cast<std::uint64_t>(grid.oy0 + j);
        for (int i = 0; i < nx; ++i) {
          const std::uint64_t gi =
              static_cast<std::uint64_t>(grid.ox0 + i);
          const std::uint64_t cell =
              gi + static_cast<std::uint64_t>(grid.Nx) *
                       (gj + static_cast<std::uint64_t>(grid.Ny) * gk);
          const double unit =
              unit_interval(microstate_bits(seed, cell, field_index));
          field.host(i, j, k) = mean + amplitude * (2.0 * unit - 1.0);
        }
      }
    }
  }
}

/**
 * \brief Build the phase-field model and solver, then seed the state.
 *
 * The communicator goes to BOTH the model (its refusal guards are collectives
 * on the model's own communicator) and the solver (its FFT and reductions).
 *
 * \param handle The handle (its model name, phases and communicator are set).
 * \throws std::exception If the model or solver construction fails.
 */
void build_phase_field(alouette_micro& handle) {
  const alouette_micro_config& config = handle.config;
  std::unique_ptr<alouette::Model> model;
  if (handle.model_name == "fission_gas") {
    model = std::make_unique<alouette::FissionGas>(
        alouette::FissionGas::kim_parameters(
            static_cast<std::size_t>(config.phases - 1)));
  } else {
    model = alouette::generated::make_model(handle.model_name);
    if (!model) {
      throw std::invalid_argument(
          "unknown model name '" + handle.model_name +
          "': S0 resolves the free-energy registry and `fission_gas`");
    }
  }
  model->set_mpi_comm(handle.mpi_comm);
  // Pinned to c2c on purpose: the frozen C ABI v2 serves byte-stable T0
  // trajectories (the ALOUETTE-MONO-1 archive and the t.* checks), so the
  // coupling must NOT follow the r2c default flip (docs/DESIGN_R2C.md D9).
  handle.solver = std::make_unique<alouette::StabilizedSemiImplicit>(
      make_grid(config), *model, kInitialPhaseFieldDt, handle.mpi_comm,
      alouette::FftKind::C2C);
  handle.model = std::move(model);
  seed_phase_field(handle);
}

/**
 * \brief Build a thermal cell from caller-provided voxel conductivities.
 *
 * Used by both `set_microstructure` and the transactional rebuild: the new
 * cell is constructed into a temporary and swapped in only on success.
 *
 * \param handle The handle (dimensions and communicator are set).
 * \param values The conductivity, (Nz, Ny, Nx) C order with x fastest.
 * \return The new cell.
 * \throws std::exception If the cell construction fails.
 */
std::unique_ptr<alouette::homogenization::thermal::ThermalCell>
make_thermal_cell(const alouette_micro& handle, const double* values) {
  alouette::Field<double> lambda =
      make_field(handle.config, "alouette_micro_lambda");
  import_c_order(values, lambda);
  return std::make_unique<
      alouette::homogenization::thermal::ThermalCell>(
      make_grid(handle.config), handle.mpi_comm, lambda);
}

/**
 * \brief Parse an evolved-field name (`u<i>`) against the model's field count.
 * \param name     The name to parse; may be NULL.
 * \param n_fields The model's field count.
 * \param index    Output: the parsed field index on success.
 * \return True when `name` is `u<i>` with `0 <= i < n_fields`.
 */
bool parse_evolved_name(const char* name, int n_fields, int* index) {
  if (name == nullptr || name[0] != 'u' || name[1] == '\0') {
    return false;
  }
  long value = 0;
  for (const char* cursor = name + 1; *cursor != '\0'; ++cursor) {
    if (*cursor < '0' || *cursor > '9') {
      return false;
    }
    value = value * 10 + (*cursor - '0');
    if (value > 1000000L) {
      return false;
    }
  }
  if (value >= n_fields) {
    return false;
  }
  *index = static_cast<int>(value);
  return true;
}

}  // namespace

/**
 * \brief The stringification indirection: expands `value` before pasting it.
 */
#define AL_MICRO_STRINGIZE_IMPL(value) #value
/**
 * \brief Stringify the ABI integer into the version string.
 */
#define AL_MICRO_STRINGIZE(value) AL_MICRO_STRINGIZE_IMPL(value)

extern "C" {

int alouette_micro_init(void) {
  try {
    if (g_state == kStateFinalized) {
      // Kokkos 4.7 cannot be re-initialised, and a second MPI_Init after an
      // owned MPI_Finalize is erroneous: the refusal is the contract, not a
      // limitation to work around.
      return AL_MICRO_ERUNTIME;
    }
    if (g_state == kStateLive) {
      return alouette::Runtime::usable() ? AL_MICRO_OK : AL_MICRO_ERUNTIME;
    }
    // The no-argument overload: the host owns argc/argv (it has none to lend).
    alouette::Runtime::init();
    if (!alouette::Runtime::usable()) {
      return AL_MICRO_ERUNTIME;
    }
    g_state = kStateLive;
    return AL_MICRO_OK;
  } catch (const std::exception&) {
    return AL_MICRO_ERUNTIME;
  } catch (...) {
    // No message surface exists on init; the code carries the fact.
    return AL_MICRO_ERUNTIME;
  }
}

int alouette_micro_finalize(void) {
  try {
    if (g_state != kStateLive) {
      // Never initialised through this surface, or already finalised: both are
      // no-ops (the second is the documented idempotence).
      return AL_MICRO_OK;
    }
    if (g_live_handles > 0) {
      return AL_MICRO_ESTATE;
    }
    alouette::Runtime::finalize();
    g_state = kStateFinalized;
    return AL_MICRO_OK;
  } catch (const std::exception&) {
    return AL_MICRO_ERUNTIME;
  } catch (...) {
    return AL_MICRO_ERUNTIME;
  }
}

alouette_micro* alouette_micro_create(const alouette_micro_config* config,
                                      void* mpi_comm, char* err, int err_len) {
  try {
    auto fail = [err, err_len](const std::string& message) -> alouette_micro* {
      write_c_string(err, err_len, message);
      return nullptr;
    };
    if (config == nullptr) {
      write_c_string(err, err_len,
                     "alouette_micro_create: config must not be NULL");
      return nullptr;
    }
    if (g_state != kStateLive) {
      write_c_string(
          err, err_len,
          "alouette_micro_create: the runtime is not initialized; call "
          "alouette_micro_init after the host's MPI_Init (and never after "
          "alouette_micro_finalize)");
      return nullptr;
    }
    if (!alouette::Runtime::usable()) {
      // The host may have finalised MPI (or the backend) behind the ABI's back.
      // Without this guard MPI_Comm_size below would be a use-after-finalize
      // instead of a refusal; every other mutating entry point already checks.
      write_c_string(
          err, err_len,
          "alouette_micro_create: the runtime is not usable (was MPI or the "
          "backend torn down behind the ABI?)");
      return nullptr;
    }
    const std::string invalid = validate_config(*config);
    if (!invalid.empty()) {
      return fail("alouette_micro_create: " + invalid);
    }
    void* const comm =
        (mpi_comm != nullptr) ? mpi_comm : alouette::Runtime::mpi_comm();
    int comm_size = 0;
    // The sanctioned MPI_Comm <-> void* boundary, in reverse.
    MPI_Comm_size(alouette::core::to_mpi_comm(comm), &comm_size);
    if (comm_size != 1) {
      write_c_string(
          err, err_len,
          "alouette_micro_create: S0 handles are serial: the communicator must "
          "have exactly one rank (the adapter passes MPI_COMM_SELF)");
      return nullptr;
    }

    auto handle = std::unique_ptr<alouette_micro>(new alouette_micro());
    handle->config = *config;
    handle->model_name =
        (config->model != nullptr) ? std::string(config->model) : std::string();
    if (config->n_parameters > 0 && config->parameters != nullptr) {
      handle->parameters.assign(config->parameters,
                                config->parameters + config->n_parameters);
    }
    // The handle owns copies; clearing the borrowed pointers keeps the stored
    // configuration from dangling once the caller frees its storage.
    handle->config.model = nullptr;
    handle->config.parameters = nullptr;
    handle->mpi_comm = comm;

    try {
      if (config->kind == AL_MICRO_THERMAL) {
        build_thermal(*handle);
      } else {
        build_phase_field(*handle);
      }
    } catch (const std::exception& error) {
      return fail(std::string("alouette_micro_create: ") + error.what());
    } catch (...) {
      write_c_string(
          err, err_len,
          "alouette_micro_create: a non-standard exception crossed the "
          "model/FFT construction");
      return nullptr;
    }
    ++g_live_handles;
    write_c_string(err, err_len, "");
    return handle.release();
  } catch (const std::exception& error) {
    try {
      write_c_string(err, err_len,
                     std::string("alouette_micro_create: ") + error.what());
    } catch (...) {
      write_c_string(err, err_len,
                     "alouette_micro_create: unexpected std::exception");
    }
    return nullptr;
  } catch (...) {
    write_c_string(
        err, err_len,
        "alouette_micro_create: a non-standard exception crossed creation");
    return nullptr;
  }
}

int alouette_micro_set_microstructure(alouette_micro* handle,
                                      const double* field, int n_dims,
                                      const int* dims) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    // The root cause stays in last_error (see refuse()).
    return AL_MICRO_ESTATE;
  }
  try {
    if (field == nullptr || dims == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_set_microstructure: field and dims must "
                    "not be NULL");
    }
    const alouette_micro_config& config = handle->config;
    if (n_dims != config.dim) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_set_microstructure: n_dims must equal the "
                    "config's dim (got " +
                        std::to_string(n_dims) + ", expected " +
                        std::to_string(config.dim) + ")");
    }
    bool shape_ok = false;
    if (config.dim == 2) {
      shape_ok = (dims[0] == config.ny && dims[1] == config.nx);
    } else {
      shape_ok = (dims[0] == config.nz && dims[1] == config.ny &&
                  dims[2] == config.nx);
    }
    if (!shape_ok) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_set_microstructure: dims must be {ny, nx} "
                    "(dim 2) or {nz, ny, nx} (dim 3), matching the config");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_set_microstructure: the runtime is not "
                    "usable (was MPI or the backend torn down behind the "
                    "handle?)");
    }
    const std::size_t total =
        static_cast<std::size_t>(config.nx) * config.ny * config.nz;

    if (config.kind == AL_MICRO_THERMAL) {
      for (std::size_t n = 0; n < total; ++n) {
        if (!std::isfinite(field[n]) || !(field[n] > 0.0)) {
          return refuse(handle, AL_MICRO_EINVAL,
                        "alouette_micro_set_microstructure: the conductivity "
                        "must be finite and positive (voxel " +
                            std::to_string(n) + " is " +
                            format_double(field[n]) + ")");
        }
      }
      try {
        std::unique_ptr<alouette::homogenization::thermal::ThermalCell>
            rebuilt = make_thermal_cell(*handle, field);
        handle->cell = std::move(rebuilt);
      } catch (const std::exception& error) {
        return refuse_internal(
            handle,
            "alouette_micro_set_microstructure: the cell rebuild failed: ",
            error.what(),
            "alouette_micro_set_microstructure: the cell rebuild failed");
      } catch (...) {
        return refuse_internal(
            handle,
            "alouette_micro_set_microstructure: a non-standard exception "
            "crossed the cell rebuild");
      }
      // A rebuilt cell has no solution: a cached lambda* would be the previous
      // microstructure's answer, which is a wrong answer that looks plausible.
      handle->has_solution = false;
      for (double& entry : handle->lambda_star) {
        entry = 0.0;
      }
      return AL_MICRO_OK;
    }

    const int n_fields = handle->solver->n_fields();
    const std::size_t values = static_cast<std::size_t>(n_fields) * total;
    for (std::size_t n = 0; n < values; ++n) {
      if (!std::isfinite(field[n])) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_set_microstructure: the state must be "
                      "finite (field " +
                          std::to_string(n / total) + ", voxel " +
                          std::to_string(n % total) + " is " +
                          format_double(field[n]) + ")");
      }
    }
    for (int a = 0; a < n_fields; ++a) {
      alouette::Field<double>& destination = handle->solver->field(a);
      import_c_order(field + static_cast<std::size_t>(a) * total, destination);
    }
    // A re-initialization restarts the micro clock; the macro clock is the
    // caller's and is untouched.
    handle->solver->set_time(0.0);
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(
        handle, "alouette_micro_set_microstructure: ", error.what(),
        "alouette_micro_set_microstructure: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_set_microstructure: unexpected non-standard exception");
  }
}

int alouette_micro_set_macro_state(alouette_micro* handle,
                                   const alouette_macro_state* state) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (state == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_set_macro_state: state must not be NULL");
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(state->gradient[axis])) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_set_macro_state: the gradient must be "
                      "finite (component " +
                          std::to_string(axis) + " is " +
                          format_double(state->gradient[axis]) + ")");
      }
    }
    for (int species = 0; species < 2; ++species) {
      if (!std::isfinite(state->chemical_potential[species])) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_set_macro_state: the chemical potentials "
                      "must be finite (species " +
                          std::to_string(species) + " is " +
                          format_double(state->chemical_potential[species]) +
                          ")");
      }
    }
    if (!std::isfinite(state->temperature)) {
      return refuse(
          handle, AL_MICRO_EINVAL,
          "alouette_micro_set_macro_state: temperature must be finite");
    }
    if (!std::isfinite(state->time) || state->time < 0.0) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_set_macro_state: time must be finite and "
                    ">= 0 (got " +
                        format_double(state->time) + ")");
    }
    if (!std::isfinite(state->dt) || !(state->dt > 0.0)) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_set_macro_state: dt must be positive and "
                    "finite (got " +
                        format_double(state->dt) + ")");
    }
    if (handle->config.case_selector == AL_MICRO_CASE_T0) {
      if (state->temperature != 0.0) {
        // The v1 refusal, unchanged: a non-zero temperature asks for the
        // T-lambda/T-feedback cases, which a T0 handle does not implement.
        // Ignoring it would be a wrong answer that looks plausible.
        return refuse(
            handle, AL_MICRO_ESTATE,
            "alouette_micro_set_macro_state: a non-zero macro temperature "
            "selects the T-lambda/T-feedback cases, which S0 refuses by design "
            "(T0 only; docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md sections 4 "
            "and 7)");
      }
    } else {
      const alouette_micro_config& config = handle->config;
      if (state->temperature == 0.0) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_set_macro_state: macro temperature is "
                      "unset (zero); " +
                          case_name(config.case_selector) +
                          " requires a value inside the declared interval [" +
                          format_double(config.t_min) + ", " +
                          format_double(config.t_max) + "] K");
      }
      if (state->temperature < config.t_min ||
          state->temperature > config.t_max) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_set_macro_state: the macro temperature " +
                          format_double(state->temperature) +
                          " K is outside the declared interval [" +
                          format_double(config.t_min) + ", " +
                          format_double(config.t_max) + "] K of " +
                          case_name(config.case_selector) +
                          "; there is no clamping and no extrapolation");
      }
      if (config.case_selector == AL_MICRO_CASE_T_FEEDBACK) {
        const double rate =
            clock_rate(config.arrhenius_a, config.t_ref, state->temperature);
        const double delta_tau = config.clock_scale * rate * state->dt;
        if (!std::isfinite(delta_tau) || !(delta_tau > 0.0)) {
          return refuse(
              handle, AL_MICRO_EINVAL,
              "alouette_micro_set_macro_state: the effective increment "
              "clock_scale * r(T) * dt is not positive and finite (got " +
                  format_double(delta_tau) +
                  "); an underflow to zero is refused, never silently "
                  "accepted");
        }
        const long long substeps = effective_substeps(config, delta_tau);
        if (substeps <= 0) {
          return refuse(
              handle, AL_MICRO_EINVAL,
              "alouette_micro_set_macro_state: the effective substep ceiling "
              "ceil(Delta_tau / h_tau_max) is not representable (Delta_tau = " +
                  format_double(delta_tau) + ", h_tau_max = " +
                  format_double(config.h_tau_max) + ")");
        }
        if (substeps > static_cast<long long>(config.n_sub_max)) {
          return refuse(
              handle, AL_MICRO_EINVAL,
              "alouette_micro_set_macro_state: the effective substep count " +
                  std::to_string(substeps) + " exceeds n_sub_max = " +
                  std::to_string(config.n_sub_max) +
                  " for Delta_tau = " + format_double(delta_tau) +
                  "; request a smaller macro step (the resource cap is "
                  "refused, never silently weakened)");
        }
      }
    }
    handle->macro = *state;
    handle->has_macro = true;
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(
        handle, "alouette_micro_set_macro_state: ", error.what(),
        "alouette_micro_set_macro_state: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_set_macro_state: unexpected non-standard exception");
  }
}

int alouette_micro_advance(alouette_micro* handle) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_advance: only AL_MICRO_PHASE_FIELD "
                    "advances a phase field; the thermal kind has no phase "
                    "field to advance (it is solved, not integrated)");
    }
    if (!handle->has_macro) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_advance: no macro state; call "
                    "alouette_micro_set_macro_state first");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_advance: the runtime is not usable (was "
                    "MPI or the backend torn down behind the handle?)");
    }
    // The T0/T-lambda effective increment: the v1 expression, UNCHANGED. The
    // archived T0 trajectory (FNV 0x4170ce4ef95557a7) and the manager's
    // per-step memcmps depend on it, and the T-lambda matrix row requires that
    // temperature never touches the clock or the substep schedule.
    double delta_tau = handle->config.clock_scale * handle->macro.dt;
    if (handle->config.case_selector == AL_MICRO_CASE_T_FEEDBACK) {
      // T-feedback: the effective clock rides on r(T) at the ACCEPTED macro
      // temperature (the lagged, old-temperature coupling). The reference
      // model's mobility is NOT scaled again: r multiplies the whole increment.
      const double rate = clock_rate(handle->config.arrhenius_a,
                                     handle->config.t_ref,
                                     handle->macro.temperature);
      delta_tau = handle->config.clock_scale * rate * handle->macro.dt;
    }
    if (!std::isfinite(delta_tau) || !(delta_tau > 0.0)) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_advance: clock_scale * dt is not positive "
                    "and finite (got " +
                        format_double(delta_tau) + ")");
    }
    int substeps = handle->config.n_sub;
    if (handle->config.case_selector == AL_MICRO_CASE_T_FEEDBACK) {
      // The substep policy follows the effective step. set_macro_state already
      // validated the same count transactionally; the checks stay here so a
      // cap violation can never reach the solver even if that contract drifts.
      const long long needed = effective_substeps(handle->config, delta_tau);
      if (needed <= 0) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_advance: the effective substep ceiling "
                      "ceil(Delta_tau / h_tau_max) is not representable "
                      "(Delta_tau = " +
                          format_double(delta_tau) + ", h_tau_max = " +
                          format_double(handle->config.h_tau_max) + ")");
      }
      if (needed > static_cast<long long>(handle->config.n_sub_max)) {
        return refuse(handle, AL_MICRO_EINVAL,
                      "alouette_micro_advance: the effective substep count " +
                          std::to_string(needed) + " exceeds n_sub_max = " +
                          std::to_string(handle->config.n_sub_max) +
                          " for Delta_tau = " + format_double(delta_tau) +
                          "; request a smaller macro step (the resource cap is "
                          "refused, never silently weakened)");
      }
      // needed <= n_sub_max and n_sub_max is an int: the cast cannot truncate.
      substeps = static_cast<int>(needed);
    }
    try {
      // The case's effective increment, then the declared substep budget: one
      // step() of dt = Delta_tau performs `substeps` updates of
      // Delta_tau/substeps and advances the micro clock by Delta_tau. A naked
      // advance() would bypass the clock and the substep policy.
      handle->solver->set_dt(delta_tau);
      handle->solver->set_substeps(substeps);
      handle->solver->step();
    } catch (const std::exception& error) {
      // A model refusal (the FissionGas Q = 0 guard, for example) arrives with
      // the model's own message, including its SELF-comm "rank 0:" prefix.
      handle->terminal = true;
      record_error_noexcept(
          handle, nullptr, error.what(),
          "alouette_micro_advance: model refusal (message allocation failed)");
      return AL_MICRO_ESTATE;
    } catch (...) {
      return refuse_internal(
          handle,
          "alouette_micro_advance: a non-standard exception crossed the step");
    }
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(
        handle, "alouette_micro_advance: ", error.what(),
        "alouette_micro_advance: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_advance: unexpected non-standard exception");
  }
}

int alouette_micro_tau(alouette_micro* handle, double* tau) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (tau == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_tau: the output must not be NULL");
    }
    if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_tau: only AL_MICRO_PHASE_FIELD has a micro "
                    "clock; the thermal kind is solved, not integrated, so it "
                    "has no tau");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_tau: the runtime is not usable (was MPI or "
                    "the backend torn down behind the handle?)");
    }
    // The ACTUAL solver clock: the readback the restart and the manager's
    // per-point clock compare against, never a commanded accumulation. Once
    // r(T) varies the two differ, which is why this export exists.
    *tau = handle->solver->time();
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(handle, "alouette_micro_tau: ", error.what(),
                           "alouette_micro_tau: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_tau: unexpected non-standard exception");
  }
}

int alouette_micro_solve(alouette_micro* handle) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (handle->config.kind != AL_MICRO_THERMAL) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_solve: only AL_MICRO_THERMAL has a steady "
                    "cell problem; the phase-field response queries are the S2 "
                    "scope");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_solve: the runtime is not usable (was MPI "
                    "or the backend torn down behind the handle?)");
    }
    try {
      for (int j = 0; j < handle->d; ++j) {
        std::array<double, 3> load{0.0, 0.0, 0.0};
        load[static_cast<std::size_t>(j)] = 1.0;
        handle->cell->set_applied_gradient(load);
        if (!handle->cell->solve(kThermalSolveMaxIter, kThermalSolveEtaTol)) {
          throw std::runtime_error(
              "the fixed point did not converge within " +
              std::to_string(kThermalSolveMaxIter) +
              " iterations; the cached response would be wrong, so the handle "
              "is terminal");
        }
        for (int i = 0; i < handle->d; ++i) {
          handle->lambda_star[i * 3 + j] = handle->cell->effective(i, j);
        }
      }
    } catch (const std::exception& error) {
      handle->terminal = true;
      handle->has_solution = false;
      record_error_noexcept(handle, "alouette_micro_solve: ", error.what(),
                            "alouette_micro_solve: cell solve failed");
      return AL_MICRO_ERUNTIME;
    } catch (...) {
      handle->has_solution = false;
      return refuse_internal(
          handle,
          "alouette_micro_solve: a non-standard exception crossed the cell "
          "solve");
    }
    handle->has_solution = true;
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    handle->has_solution = false;
    return refuse_internal(handle, "alouette_micro_solve: ", error.what(),
                           "alouette_micro_solve: unexpected std::exception");
  } catch (...) {
    handle->has_solution = false;
    return refuse_internal(
        handle, "alouette_micro_solve: unexpected non-standard exception");
  }
}

int alouette_micro_effective(alouette_micro* handle, double* lambda_star) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (lambda_star == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_effective: the output must not be NULL");
    }
    if (handle->config.kind != AL_MICRO_THERMAL) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_effective: only AL_MICRO_THERMAL has an "
                    "effective conductivity");
    }
    if (!handle->has_solution) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_effective: no completed solve; call "
                    "alouette_micro_solve first");
    }
    for (int i = 0; i < handle->d; ++i) {
      for (int j = 0; j < handle->d; ++j) {
        lambda_star[i * handle->d + j] = handle->lambda_star[i * 3 + j];
      }
    }
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(
        handle, "alouette_micro_effective: ", error.what(),
        "alouette_micro_effective: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_effective: unexpected non-standard exception");
  }
}

int alouette_micro_flux(alouette_micro* handle, double* flux) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (flux == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_flux: the output must not be NULL");
    }
    if (handle->config.kind != AL_MICRO_THERMAL) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_flux: only AL_MICRO_THERMAL has a mean "
                    "current");
    }
    if (!handle->has_solution) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_flux: no completed solve; call "
                    "alouette_micro_solve first");
    }
    if (!handle->has_macro) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_flux: no macro state; call "
                    "alouette_micro_set_macro_state first");
    }
    for (int i = 0; i < handle->d; ++i) {
      double sum = 0.0;
      for (int j = 0; j < handle->d; ++j) {
        sum += handle->lambda_star[i * 3 + j] * handle->macro.gradient[j];
      }
      flux[i] = sum;
    }
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(handle, "alouette_micro_flux: ", error.what(),
                           "alouette_micro_flux: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_flux: unexpected non-standard exception");
  }
}

int alouette_micro_exchange(alouette_micro* handle, double* exchange) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (exchange == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_exchange: the output must not be NULL");
    }
    // Lane F scope. No reservoir term exists in S0, so the output is NOT
    // touched: a fabricated zero would be indistinguishable from a converged
    // "no exchange".
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_exchange: the Lane F reservoir exchange is S4 "
                  "scope; S0 implements no reservoir term, so the stored "
                  "chemical potentials drive nothing");
  } catch (const std::exception& error) {
    return refuse_internal(
        handle, "alouette_micro_exchange: ", error.what(),
        "alouette_micro_exchange: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_exchange: unexpected non-standard exception");
  }
}

int alouette_micro_field(alouette_micro* handle, const char* name, double* data,
                         int* dims) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (name == nullptr || data == nullptr || dims == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_field: name, data and dims must not be "
                    "NULL");
    }
    if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_field: only AL_MICRO_PHASE_FIELD carries "
                    "fields (the thermal kind has an effective response, not a "
                    "state)");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_field: the runtime is not usable (was MPI "
                    "or the backend torn down behind the handle?)");
    }
    alouette::StabilizedSemiImplicit& solver = *handle->solver;
    const int n_fields = solver.n_fields();
    int index = 0;
    if (parse_evolved_name(name, n_fields, &index)) {
      export_c_order(solver.field(index), data, dims);
      return AL_MICRO_OK;
    }

    // A derived field is COLLECTIVE on the model's communicator (the FissionGas
    // contract), which is the handle's communicator: MPI_COMM_SELF for S0.
    alouette::ConstFields view;
    view.reserve(static_cast<std::size_t>(n_fields));
    for (int a = 0; a < n_fields; ++a) {
      view.emplace_back(solver.field(a));
    }
    const alouette::Field<double>& sample = solver.field(0);
    alouette::Field<double> derived("alouette_micro_derived",
                                    sample.extent(0), sample.extent(1),
                                    sample.extent(2));
    bool provided = false;
    try {
      provided = handle->model->derived_field(name, view, derived);
    } catch (const std::exception& error) {
      record_error_noexcept(
          handle, "alouette_micro_field: the model refused the derived field: ",
          error.what(),
          "alouette_micro_field: the model refused the derived field");
      return AL_MICRO_ESTATE;
    } catch (...) {
      return refuse_internal(
          handle,
          "alouette_micro_field: a non-standard exception crossed the derived "
          "field");
    }
    if (!provided) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_field: unknown field name '" +
                        std::string(name) +
                        "': not an evolved field (`u<i>`) and the model "
                        "answers no derived field by that name");
    }
    export_c_order(derived, data, dims);
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(handle, "alouette_micro_field: ", error.what(),
                           "alouette_micro_field: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_field: unexpected non-standard exception");
  }
}

int alouette_micro_property_field(alouette_micro* handle, double* data,
                                  int* dims, long long* band_voxels,
                                  long long* fallback_voxels) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (data == nullptr || dims == nullptr || band_voxels == nullptr ||
        fallback_voxels == nullptr) {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_property_field: data, dims, band_voxels "
                    "and fallback_voxels must not be NULL");
    }
    const int case_id = handle->config.case_selector;
    if (!is_temperature_case(case_id)) {
      // A T0 or Lane F handle keeps its own threshold mechanism: this query
      // does not replace it, and serving one here would silently move that
      // fingerprint.
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_property_field: the property query is the "
                    "temperature cases' surface; this handle is " +
                        case_name(case_id) +
                        " and keeps its own threshold map (the T0 fingerprint "
                        "does not move)");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_property_field: the runtime is not usable "
                    "(was MPI or the backend torn down behind the handle?)");
    }
    if (!handle->has_macro) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_property_field: no macro state; call "
                    "alouette_micro_set_macro_state first (its accepted "
                    "temperature is the law's only input)");
    }
    const alouette_micro_config& config = handle->config;
    // The phase values come from THIS handle's law at the ACCEPTED macro
    // temperature. The caller never supplies them: a second transcription of
    // the law on the caller's side is the mirror bug class this query exists to
    // avoid.
    const double temperature = handle->macro.temperature;
    const double lambda_1 =
        law_value(config.lambda_1_ref, config.b_1, config.t_ref, temperature);
    const double lambda_2 =
        law_value(config.lambda_2_ref, config.b_2, config.t_ref, temperature);
    if (!std::isfinite(lambda_1) || !(lambda_1 > 0.0) ||
        !std::isfinite(lambda_2) || !(lambda_2 > 0.0)) {
      // set_macro_state validated the full declared interval, so reaching this
      // is a library defect, not a caller error: name it as one and stop.
      return refuse_internal(
          handle,
          "alouette_micro_property_field: the phase conductivities at T = " +
              format_double(temperature) +
              " are not finite and positive (" + format_double(lambda_1) +
              ", " + format_double(lambda_2) +
              "); set_macro_state validated the declared interval, so this is "
              "an internal defect");
    }
    if (!handle->property_map) {
      // LAZY: a T0 handle never builds a second FFT backend. The pair was
      // validated at create (c2 > c1), so a construction throw is an internal
      // defect, not a caller refusal.
      try {
        handle->property_map = std::make_unique<
            alouette::homogenization::composite::PhaseFieldMap>(
            handle->solver->grid(), handle->mpi_comm, config.coexistence[0],
            config.coexistence[1]);
      } catch (const std::exception& error) {
        return refuse_internal(
            handle,
            "alouette_micro_property_field: the property map construction "
            "failed: ",
            error.what(),
            "alouette_micro_property_field: the property map construction "
            "failed");
      } catch (...) {
        return refuse_internal(
            handle,
            "alouette_micro_property_field: a non-standard exception crossed "
            "the property map construction");
      }
    }
    // `spinodal_ch`'s field 0 IS the conserved phi (no non-conserved fields),
    // and the temperature cases are validated to that model at create.
    std::unique_ptr<alouette::Field<double>> property;
    try {
      const alouette::homogenization::composite::InterfaceGeometry geometry =
          handle->property_map->compute(handle->solver->field(0));
      const alouette::homogenization::composite::ScalarMap map =
          static_cast<alouette::homogenization::composite::ScalarMap>(
              config.map_id);
      property = std::make_unique<alouette::Field<double>>(
          handle->property_map->scalar_property(geometry, map, lambda_1,
                                                lambda_2));
      // The M6 monitors are GLOBAL (the map reduces them): transfer them as
      // they are, never recomputed here.
      *band_voxels = static_cast<long long>(geometry.band_voxels);
      *fallback_voxels = static_cast<long long>(geometry.fallback_voxels);
    } catch (const std::exception& error) {
      // The evolved field failed the map's own coordinated validations. Mirror
      // the advance model-exception path: the caller-supplied state produced
      // it, and the handle may now hold a state the query cannot serve.
      handle->terminal = true;
      record_error_noexcept(
          handle,
          "alouette_micro_property_field: the property map refused the evolved "
          "field: ",
          error.what(),
          "alouette_micro_property_field: the property map refused the evolved "
          "field");
      return AL_MICRO_ESTATE;
    } catch (...) {
      return refuse_internal(
          handle,
          "alouette_micro_property_field: a non-standard exception crossed the "
          "property map");
    }
    try {
      export_c_order(*property, data, dims);
    } catch (const std::exception& error) {
      return refuse_internal(
          handle,
          "alouette_micro_property_field: exporting the local slab failed: ",
          error.what(),
          "alouette_micro_property_field: exporting the local slab failed");
    } catch (...) {
      return refuse_internal(
          handle,
          "alouette_micro_property_field: a non-standard exception crossed the "
          "slab export");
    }
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(
        handle, "alouette_micro_property_field: ", error.what(),
        "alouette_micro_property_field: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_property_field: unexpected non-standard exception");
  }
}

int alouette_micro_save(alouette_micro* handle, const char* path) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (path == nullptr || path[0] == '\0') {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_save: path must not be NULL or empty");
    }
    if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_save: the thermal kind has no checkpoint "
                    "in S0; the solver checkpoint is the phase-field path");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_save: the runtime is not usable");
    }
    try {
      handle->solver->save_checkpoint(path);
    } catch (const std::exception& error) {
      record_error_noexcept(handle, "alouette_micro_save: ", error.what(),
                            "alouette_micro_save: checkpoint write failed");
      return AL_MICRO_ERUNTIME;
    } catch (...) {
      return refuse_internal(
          handle,
          "alouette_micro_save: a non-standard exception crossed the "
          "checkpoint write");
    }
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(handle, "alouette_micro_save: ", error.what(),
                           "alouette_micro_save: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_save: unexpected non-standard exception");
  }
}

int alouette_micro_load(alouette_micro* handle, const char* path) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  try {
    if (path == nullptr || path[0] == '\0') {
      return refuse(handle, AL_MICRO_EINVAL,
                    "alouette_micro_load: path must not be NULL or empty");
    }
    if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
      return refuse(handle, AL_MICRO_ESTATE,
                    "alouette_micro_load: the thermal kind has no checkpoint "
                    "in S0; the solver checkpoint is the phase-field path");
    }
    if (!alouette::Runtime::usable()) {
      return refuse(handle, AL_MICRO_ERUNTIME,
                    "alouette_micro_load: the runtime is not usable");
    }
    try {
      // The solver's restore is transactional: a rejected file leaves the live
      // fields byte-identical, so a refused load does not make the handle
      // terminal.
      // ABI v2 assigns its effective dt/substeps on EVERY advance. A fresh
      // handle has a placeholder dt, not a requested continuation schedule.
      // Preserve that frozen contract with a narrow timestep-only permission;
      // physics, scheme/filter, history and legacy-verification guards stay on.
      alouette::CheckpointRestartOptions options;
      options.allow_timestep_change = true;
      handle->solver->load_checkpoint(path, options);
    } catch (const std::exception& error) {
      record_error_noexcept(
          handle,
          "alouette_micro_load: the checkpoint file was refused: ",
          error.what(),
          "alouette_micro_load: the checkpoint file was refused");
      return AL_MICRO_EINVAL;
    } catch (...) {
      return refuse_internal(
          handle,
          "alouette_micro_load: a non-standard exception crossed the "
          "checkpoint read");
    }
    return AL_MICRO_OK;
  } catch (const std::exception& error) {
    return refuse_internal(handle, "alouette_micro_load: ", error.what(),
                           "alouette_micro_load: unexpected std::exception");
  } catch (...) {
    return refuse_internal(
        handle, "alouette_micro_load: unexpected non-standard exception");
  }
}

int alouette_micro_last_error(alouette_micro* handle, char* err, int err_len) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  try {
    if (err != nullptr && err_len > 0) {
      if (handle->fallback_last_error != nullptr) {
        write_c_string(err, err_len, handle->fallback_last_error);
      } else {
        write_c_string(err, err_len, handle->last_error);
      }
    }
    return AL_MICRO_OK;
  } catch (const std::exception&) {
    write_c_string(err, err_len,
                   "alouette_micro_last_error: unexpected std::exception");
    return AL_MICRO_EINTERNAL;
  } catch (...) {
    write_c_string(
        err, err_len,
        "alouette_micro_last_error: unexpected non-standard exception");
    return AL_MICRO_EINTERNAL;
  }
}

void alouette_micro_destroy(alouette_micro* handle) {
  if (handle == nullptr) {
    return;
  }
  if (g_live_handles > 0) {
    --g_live_handles;
  }
  try {
    delete handle;
  } catch (const std::exception&) {
  } catch (...) {
  }
}

const char* alouette_micro_version(void) {
  return "alouette-micro/" AL_MICRO_STRINGIZE(ALOUETTE_MICRO_ABI_VERSION);
}

}  // extern "C"
