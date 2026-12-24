// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file test_coupling_abi.cxx
 * \brief S0 check: the C ABI's serial contract -- the thermal cell's exact
 *        uniform response, the phase-field clock and seed, the refusal
 *        protocol, and the ordered lifecycle.
 * \author Tommaso Barani
 */
#include "alouette/coupling/alouette_micro.h"

#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "gold.h"

namespace {

/// Checks failed so far; the exit code.
int g_failures = 0;

/// 2 pi (strict C++20 has no M_PI).
constexpr double kTwoPi = 6.283185307179586476925286766559;
/// The micro cell's edge, in voxels.
constexpr int kN = 16;
/// The thermal fixture's conductivity.
constexpr double kLambda = 5.0;
/// The declared second-phase conductivity (unused by the S0 response, but the
/// configuration requires both parameters).
constexpr double kLambdaSecondPhase = 2.0;

/// The thermal parameters, file scope so the config's pointer outlives create.
double g_thermal_parameters[2] = {kLambda, kLambdaSecondPhase};
/// A dummy parameter array for the phase-field refusal cases.
double g_dummy_parameter = 1.0;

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

/// The thermal fixture: a 16 x 16 cell of uniform lambda = 5.
alouette_micro_config thermalConfig() {
  alouette_micro_config config{};
  config.kind = AL_MICRO_THERMAL;
  config.dim = 2;
  config.nx = kN;
  config.ny = kN;
  config.nz = 1;
  config.lx = 1.0;
  config.ly = 1.0;
  config.model = nullptr;
  config.parameters = g_thermal_parameters;
  config.n_parameters = 2;
  config.phases = 0;
  config.coexistence[0] = 0.0;
  config.coexistence[1] = 1.0;
  config.clock_scale = 1.0;
  config.seed = 42;
  config.n_sub = 1;
  // v2 requires the case to be explicit; the S0 pin is the isothermal one.
  config.case_selector = AL_MICRO_CASE_T0;
  return config;
}

/// The phase-field fixture: spinodal_ch on a 16 x 16 periodic cell.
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
  config.coexistence[0] = -1.0;
  config.coexistence[1] = 1.0;
  config.clock_scale = 1.0;
  config.seed = 7;
  config.n_sub = 2;
  // v2 requires the case to be explicit; this check pins the T0 clock.
  config.case_selector = AL_MICRO_CASE_T0;
  return config;
}

/**
 * \brief Assert that a configuration is refused with a message naming why.
 * \param label  What the refusal case is, for the failure message.
 * \param config The configuration to try.
 * \param needle The distinguishing substring the message must carry.
 */
void expectCreateRefused(const char* label, const alouette_micro_config& config,
                           const char* needle) {
  char err[512] = {0};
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
 * \brief The thermal half: exact response, refusals, transactional rebuild.
 *
 * The block is a function so that the handle cannot outlive it: the lifecycle
 * tail must see zero live handles or finalize refuses (which is itself the
 * contract).
 */
void runThermalBlock() {
  alouette_micro_config config = thermalConfig();
  char err[512] = {0};
  alouette_micro* handle =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(handle != nullptr, std::string("the thermal create failed: ") + err);
  if (handle == nullptr) {
    return;
  }
  check(err[0] == '\0', "a successful create wrote a message into err");

  // The response is state-dependent: no solve yet.
  double lambda_star[9] = {0};
  check(alouetteMicroEffective(handle, lambda_star) == AL_MICRO_ESTATE,
        "effective before a solve was not a state refusal");
  check(contains(lastErrorOf(handle), "no completed solve"),
        "the pre-solve effective refusal does not name the missing solve: " +
            lastErrorOf(handle));
  double flux[2] = {0};
  check(alouetteMicroFlux(handle, flux) == AL_MICRO_ESTATE,
        "flux before a solve was not a state refusal");

  alouette_macro_state macro{};
  macro.gradient[0] = 1.0;
  macro.time = 0.0;
  macro.dt = 1e-3;
  check(alouetteMicroSetMacroState(handle, &macro) == AL_MICRO_OK,
        "a valid macro state was refused: " + lastErrorOf(handle));

  check(alouetteMicroSolve(handle) == AL_MICRO_OK,
        "the uniform thermal cell did not solve: " + lastErrorOf(handle));
  check(alouetteMicroEffective(handle, lambda_star) == AL_MICRO_OK,
        "effective after a solve was refused: " + lastErrorOf(handle));
  g_failures += gold::checkAbs("coupling_abi.lambda_star_xx", lambda_star[0],
                                kLambda, 1e-9);
  g_failures += gold::checkAbs("coupling_abi.lambda_star_xy", lambda_star[1],
                                0.0, 1e-9);
  g_failures += gold::checkAbs("coupling_abi.lambda_star_yx", lambda_star[2],
                                0.0, 1e-9);
  g_failures += gold::checkAbs("coupling_abi.lambda_star_yy", lambda_star[3],
                                kLambda, 1e-9);
  check(alouetteMicroFlux(handle, flux) == AL_MICRO_OK,
        "flux after a solve was refused: " + lastErrorOf(handle));
  g_failures +=
      gold::checkAbs("coupling_abi.flux_x", flux[0], kLambda, 1e-9);
  g_failures += gold::checkAbs("coupling_abi.flux_y", flux[1], 0.0, 1e-9);

  // The S4 named refusal, and the output is NOT touched: a fabricated zero
  // would be indistinguishable from a converged "no exchange".
  double exchange[2] = {-123.0, 456.0};
  check(alouetteMicroExchange(handle, exchange) == AL_MICRO_ESTATE,
        "exchange was not a named refusal");
  check(exchange[0] == -123.0 && exchange[1] == 456.0,
        "exchange wrote its output despite refusing");
  check(contains(lastErrorOf(handle), "S4"),
        "the exchange refusal does not name its scope: " + lastErrorOf(handle));

  // The thermal kind has no phase field to advance.
  check(alouetteMicroAdvance(handle) == AL_MICRO_ESTATE,
        "advance on the thermal kind was not refused");
  check(contains(lastErrorOf(handle), "thermal kind"),
        "the thermal advance refusal does not name the kind: " +
            lastErrorOf(handle));

  // The S3a reservation: a non-zero temperature is refused, not ignored.
  alouette_macro_state hot = macro;
  hot.temperature = 300.0;
  check(alouetteMicroSetMacroState(handle, &hot) == AL_MICRO_ESTATE,
        "a non-zero macro temperature was not refused");
  check(contains(lastErrorOf(handle), "T-lambda"),
        "the temperature refusal does not name the S3a reservation: " +
            lastErrorOf(handle));

  // The transactional rule: the refused state replaced nothing, so the
  // previously solved response is still served.
  double flux_after[2] = {0.0, 0.0};
  check(alouetteMicroFlux(handle, flux_after) == AL_MICRO_OK,
        "a refused macro state replaced the valid one: " +
            lastErrorOf(handle));
  check(flux_after[0] == flux[0] && flux_after[1] == flux[1],
        "the served flux changed after a refused macro state");

  // Caller-shaped macro states.
  alouette_macro_state bad = macro;
  bad.dt = 0.0;
  check(alouetteMicroSetMacroState(handle, &bad) == AL_MICRO_EINVAL,
        "a zero dt was not an input refusal");
  bad = macro;
  bad.gradient[2] = std::numeric_limits<double>::quiet_NaN();
  check(alouetteMicroSetMacroState(handle, &bad) == AL_MICRO_EINVAL,
        "a NaN gradient was not an input refusal");
  bad = macro;
  bad.time = -1.0;
  check(alouetteMicroSetMacroState(handle, &bad) == AL_MICRO_EINVAL,
        "a negative macro time was not an input refusal");

  // Microstructure refusals leave the handle usable and the previous response
  // intact.
  std::vector<double> lambda(kN * kN, kLambda);
  int dims2[2] = {kN, kN};
  int dims3[3] = {1, kN, kN};
  check(alouetteMicroSetMicrostructure(handle, lambda.data(), 3, dims3) ==
            AL_MICRO_EINVAL,
        "a 3D shape was accepted by a 2D handle");
  lambda[0] = -1.0;
  check(alouetteMicroSetMicrostructure(handle, lambda.data(), 2, dims2) ==
            AL_MICRO_EINVAL,
        "a negative conductivity was accepted");
  lambda[0] = std::numeric_limits<double>::quiet_NaN();
  check(alouetteMicroSetMicrostructure(handle, lambda.data(), 2, dims2) ==
            AL_MICRO_EINVAL,
        "a NaN conductivity was accepted");
  check(alouetteMicroEffective(handle, lambda_star) == AL_MICRO_OK,
        "a refused rebuild invalidated the previous response");
  g_failures += gold::checkAbs("coupling_abi.lambda_star_xx_after_refusal",
                                lambda_star[0], kLambda, 1e-9);

  // A completed rebuild invalidates the cached response (a stale lambda* is a
  // wrong answer that looks plausible), and a fresh solve restores it.
  lambda[0] = kLambda;
  check(alouetteMicroSetMicrostructure(handle, lambda.data(), 2, dims2) ==
            AL_MICRO_OK,
        "a valid rebuild was refused: " + lastErrorOf(handle));
  check(alouetteMicroEffective(handle, lambda_star) == AL_MICRO_ESTATE,
        "a completed rebuild left the OLD response valid");
  check(alouetteMicroSolve(handle) == AL_MICRO_OK,
        "the rebuilt cell did not solve: " + lastErrorOf(handle));
  check(alouetteMicroEffective(handle, lambda_star) == AL_MICRO_OK,
        "effective after the rebuild solve was refused");
  g_failures += gold::checkAbs("coupling_abi.lambda_star_xx_rebuilt",
                                lambda_star[0], kLambda, 1e-9);

  // The phase-field queries are named refusals on the thermal kind.
  double field_values[kN * kN] = {0};
  int field_dims[3] = {0, 0, 0};
  check(alouetteMicroField(handle, "u0", field_values, field_dims) ==
            AL_MICRO_ESTATE,
        "field() on the thermal kind was not refused");
  check(alouetteMicroSave(handle, "coupling_abi_never.h5") ==
            AL_MICRO_ESTATE,
        "save() on the thermal kind was not refused");
  check(alouetteMicroLoad(handle, "coupling_abi_never.h5") ==
            AL_MICRO_ESTATE,
        "load() on the thermal kind was not refused");

  alouetteMicroDestroy(handle);
}

/// Every configuration refusal the S0 contract promises, one case each.
void runCreateRefusals() {
  {
    alouette_micro_config config = thermalConfig();
    config.coexistence[0] = 0.0;
    config.coexistence[1] = 0.0;
    expectCreateRefused("zero coexistence pair", config, "coexistence");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.clock_scale = 0.0;
    expectCreateRefused("zero clock_scale", config, "clock_scale");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.n_sub = 0;
    expectCreateRefused("zero n_sub", config, "n_sub");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.nz = 2;
    expectCreateRefused("dim 2 with nz > 1", config, "dim 2 requires nz");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.dim = 3;
    config.nz = 1;
    expectCreateRefused("dim 3 with nz == 1", config,
                          "dim 3 requires nz");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.nx = 0;
    expectCreateRefused("zero nx", config, "extents");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.dim = 4;
    expectCreateRefused("dim 4", config, "dim must be 2 or 3");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.kind = 0;
    expectCreateRefused("unknown kind", config, "kind must be");
  }
  {
    alouette_micro_config config = thermalConfig();
    config.n_parameters = 1;
    expectCreateRefused("thermal with one parameter", config, "exactly 2");
  }
  {
    alouette_micro_config config = thermalConfig();
    g_thermal_parameters[0] = 0.0;
    expectCreateRefused("non-positive lambda", config, "finite and positive");
    g_thermal_parameters[0] = kLambda;
  }
  {
    alouette_micro_config config = thermalConfig();
    config.model = "spinodal_ch";
    expectCreateRefused("thermal with a model name", config,
                          "takes no model");
  }
  {
    alouette_micro_config config = phaseFieldConfig();
    config.model = nullptr;
    expectCreateRefused("phase field without a model", config,
                          "requires a model name");
  }
  {
    alouette_micro_config config = phaseFieldConfig();
    config.model = "not_a_model";
    expectCreateRefused("unknown model name", config, "unknown model");
  }
  {
    alouette_micro_config config = phaseFieldConfig();
    config.parameters = &g_dummy_parameter;
    config.n_parameters = 1;
    expectCreateRefused("phase field with parameters", config,
                          "no parameters");
  }
  {
    alouette_micro_config config = phaseFieldConfig();
    config.model = "fission_gas";
    config.phases = 1;
    expectCreateRefused("fission_gas with one phase", config, "phases");
  }
  {
    alouette_micro_config config = phaseFieldConfig();
    config.phases = -1;
    expectCreateRefused("negative phases", config, "phases must be >= 0");
  }
}

/**
 * \brief The phase-field half: seed determinism, the clock, and the
 *        checkpoint round trip.
 * \param checkpoint_path Where the save/load round trip writes.
 */
void runPhaseFieldBlock(const char* checkpoint_path) {
  alouette_micro_config config = phaseFieldConfig();
  char err[512] = {0};
  alouette_micro* first =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(first != nullptr, std::string("the phase-field create failed: ") + err);
  alouette_micro* twin =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(twin != nullptr, std::string("the twin create failed: ") + err);
  config.seed = 8;
  alouette_micro* other =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(other != nullptr, std::string("the other-seed create failed: ") + err);
  if (first == nullptr || twin == nullptr || other == nullptr) {
    alouetteMicroDestroy(first);
    alouetteMicroDestroy(twin);
    alouetteMicroDestroy(other);
    return;
  }

  const std::size_t cells = static_cast<std::size_t>(kN) * kN;
  std::vector<double> seed_first(cells);
  std::vector<double> seed_twin(cells);
  std::vector<double> seed_other(cells);
  int dims[3] = {0, 0, 0};
  check(alouetteMicroField(first, "u0", seed_first.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) on the phase-field handle was refused: " +
            lastErrorOf(first));
  check(dims[0] == 1 && dims[1] == kN && dims[2] == kN,
        "field() reported a shape other than {nz, ny, nx}");
  check(alouetteMicroField(twin, "u0", seed_twin.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) on the twin was refused: " + lastErrorOf(twin));
  check(alouetteMicroField(other, "u0", seed_other.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) on the other-seed handle was refused: " +
            lastErrorOf(other));
  check(std::memcmp(seed_first.data(), seed_twin.data(),
                    cells * sizeof(double)) == 0,
        "two handles with the same seed hold different states");
  check(std::memcmp(seed_first.data(), seed_other.data(),
                    cells * sizeof(double)) != 0,
        "two handles with different seeds hold the same state");

  // The seed is a perturbation around the coexistence mean (0 for spinodal's
  // (-1, +1) pair) of 5 % of the half-range, not an arbitrary field.
  double mean = 0.0;
  double extreme = 0.0;
  for (double value : seed_first) {
    mean += value;
    extreme = std::max(extreme, std::abs(value));
  }
  mean /= static_cast<double>(cells);
  g_failures +=
      gold::checkAbs("coupling_abi.seed_mean", mean, 0.0, 1e-2);
  g_failures += gold::checkLe("coupling_abi.seed_extreme", extreme, 0.05);

  // Reading an out-of-range or unknown name is an input refusal.
  double scratch[cells];
  int scratch_dims[3] = {0, 0, 0};
  check(alouetteMicroField(first, "u1", scratch, scratch_dims) ==
            AL_MICRO_EINVAL,
        "an out-of-range field index was accepted");
  check(alouetteMicroField(first, "not_a_field", scratch, scratch_dims) ==
            AL_MICRO_EINVAL,
        "an unknown field name was accepted");
  check(contains(lastErrorOf(first), "unknown field name"),
        "the unknown-name refusal does not name the field: " +
            lastErrorOf(first));

  // No macro state yet: the advance is a state refusal.
  check(alouetteMicroAdvance(first) == AL_MICRO_ESTATE,
        "an advance without a macro state was not refused");
  check(contains(lastErrorOf(first), "no macro state"),
        "the pre-state advance refusal does not name the macro state: " +
            lastErrorOf(first));

  // The response queries are the S2 scope on this kind.
  check(alouetteMicroSolve(first) == AL_MICRO_ESTATE,
        "solve() on the phase-field kind was not refused");
  check(contains(lastErrorOf(first), "S2"),
        "the phase-field solve refusal does not name its scope: " +
            lastErrorOf(first));
  check(alouetteMicroEffective(first, scratch) == AL_MICRO_ESTATE,
        "effective() on the phase-field kind was not refused");
  check(alouetteMicroFlux(first, scratch) == AL_MICRO_ESTATE,
        "flux() on the phase-field kind was not refused");

  // A non-zero temperature is the S3a reservation here too, and a refused
  // state leaves the handle without one.
  alouette_macro_state macro{};
  macro.dt = 1e-3;
  macro.temperature = 300.0;
  check(alouetteMicroSetMacroState(first, &macro) == AL_MICRO_ESTATE,
        "a non-zero temperature was accepted on the phase-field kind");
  check(alouetteMicroAdvance(first) == AL_MICRO_ESTATE,
        "the refused temperature still stored a macro state");
  check(contains(lastErrorOf(first), "no macro state"),
        "the transactional check does not show the missing macro state: " +
            lastErrorOf(first));

  macro.temperature = 0.0;
  check(alouetteMicroSetMacroState(first, &macro) == AL_MICRO_OK,
        "a valid macro state was refused: " + lastErrorOf(first));
  check(alouetteMicroSetMacroState(twin, &macro) == AL_MICRO_OK,
        "the twin refused the same macro state: " + lastErrorOf(twin));

  // The clock: n_sub = 2 and Delta_tau = clock_scale * dt = 1e-3 per advance.
  check(alouetteMicroAdvance(first) == AL_MICRO_OK,
        "the first advance failed: " + lastErrorOf(first));
  check(alouetteMicroAdvance(twin) == AL_MICRO_OK,
        "the twin's first advance failed: " + lastErrorOf(twin));
  std::vector<double> advanced_first(cells);
  std::vector<double> advanced_twin(cells);
  check(alouetteMicroField(first, "u0", advanced_first.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) after the advance was refused: " +
            lastErrorOf(first));
  check(alouetteMicroField(twin, "u0", advanced_twin.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) on the advanced twin was refused: " +
            lastErrorOf(twin));
  check(std::memcmp(advanced_first.data(), seed_first.data(),
                    cells * sizeof(double)) != 0,
        "advance left the state unchanged (the clock is not wired)");
  check(std::memcmp(advanced_first.data(), advanced_twin.data(),
                    cells * sizeof(double)) == 0,
        "two identical handles diverged after one advance");

  // A second advance, same dt on both: still bit-identical (the schedule and
  // the substep policy are deterministic).
  check(alouetteMicroAdvance(first) == AL_MICRO_OK,
        "the second advance failed: " + lastErrorOf(first));
  check(alouetteMicroAdvance(twin) == AL_MICRO_OK,
        "the twin's second advance failed: " + lastErrorOf(twin));
  std::vector<double> twice_first(cells);
  std::vector<double> twice_twin(cells);
  check(alouetteMicroField(first, "u0", twice_first.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) after the second advance was refused");
  check(alouetteMicroField(twin, "u0", twice_twin.data(), dims) ==
            AL_MICRO_OK,
        "field(u0) on the twice-advanced twin was refused");
  check(std::memcmp(twice_first.data(), twice_twin.data(),
                    cells * sizeof(double)) == 0,
        "two identical handles diverged after two advances");

  // The checkpoint round trip: a fresh handle (different seed) loads the
  // state byte-for-byte.
  check(alouetteMicroSave(first, checkpoint_path) == AL_MICRO_OK,
        std::string("save failed: ") + lastErrorOf(first));
  config.seed = 999;
  alouette_micro* restored =
      alouetteMicroCreate(&config, selfComm(), err, sizeof err);
  check(restored != nullptr,
        std::string("the restore-target create failed: ") + err);
  if (restored != nullptr) {
    std::vector<double> loaded(cells);
    check(alouetteMicroLoad(restored, checkpoint_path) == AL_MICRO_OK,
          std::string("load failed: ") + lastErrorOf(restored));
    check(alouetteMicroField(restored, "u0", loaded.data(), dims) ==
              AL_MICRO_OK,
          "field(u0) after the load was refused: " +
              lastErrorOf(restored));
    check(std::memcmp(loaded.data(), twice_first.data(),
                      cells * sizeof(double)) == 0,
          "the checkpoint round trip changed the state");
    // A rejected file is transactional: the live fields stay byte-identical.
    check(alouetteMicroLoad(restored, "coupling_abi_missing.h5") ==
              AL_MICRO_EINVAL,
          "loading a missing file was not refused as EINVAL");
    check(alouetteMicroField(restored, "u0", loaded.data(), dims) ==
              AL_MICRO_OK,
          "field(u0) after the refused load was refused");
    check(std::memcmp(loaded.data(), twice_first.data(),
                      cells * sizeof(double)) == 0,
          "a refused load modified the live state");
    alouetteMicroDestroy(restored);
  }

  alouetteMicroDestroy(first);
  alouetteMicroDestroy(twin);
  alouetteMicroDestroy(other);
}

}  // namespace

/**
 * \brief Test entry point: the ordered host lifecycle around the whole S0
 *        surface.
 * \param argc Forwarded to MPI_Init, and argv[1] optionally names the
 *             save/load scratch file.
 * \param argv The process arguments.
 * \return 0 when every check passed, non-zero otherwise.
 */
int main(int argc, char** argv) {
  // The HOST owns MPI: it comes up before alouetteMicroInit and goes down
  // after alouetteMicroFinalize, exactly as the header's lifecycle says.
  MPI_Init(&argc, &argv);
  const char* checkpoint_path =
      (argc > 1) ? argv[1] : "coupling_abi_roundtrip.h5";

  static_assert(ALOUETTE_MICRO_ABI_VERSION == 2,
                "this check pins ABI version 2; a bump needs a new check");
  check(std::string(alouetteMicroVersion()) == "alouette-micro/2",
        std::string("the version string is not the ABI integer's: ") +
            alouetteMicroVersion());

  check(alouetteMicroInit() == AL_MICRO_OK,
        "alouetteMicroInit failed on a live MPI");
  check(alouetteMicroInit() == AL_MICRO_OK,
        "a second init before finalize is not a no-op");

  runThermalBlock();
  runCreateRefusals();
  runPhaseFieldBlock(checkpoint_path);

  // The live-handle finalize refusal: while one handle exists, finalize must
  // tear NOTHING down (it returns AL_MICRO_ESTATE), and the runtime must stay
  // usable. The tail's successful finalize below is the second half of the
  // pin: refusing here did not poison the state machine.
  {
    char err[512] = {0};
    alouette_micro_config config = thermalConfig();
    alouette_micro* live =
        alouetteMicroCreate(&config, selfComm(), err, sizeof err);
    check(live != nullptr,
          std::string("the live-handle create failed: ") + err);
    if (live != nullptr) {
      check(alouetteMicroFinalize() == AL_MICRO_ESTATE,
            "finalize tore the runtime down with a live handle");
      check(alouetteMicroInit() == AL_MICRO_OK,
            "a refused finalize left the runtime unusable");
      alouetteMicroDestroy(live);
    }
  }

  // The lifecycle tail: every handle is gone, so finalize succeeds; it is
  // idempotent; and after an owned teardown init is refused WITHOUT touching
  // Kokkos (the forbidden init/finalize/init cycle is never exercised).
  check(alouetteMicroFinalize() == AL_MICRO_OK,
        "finalize with no live handles failed");
  check(alouetteMicroFinalize() == AL_MICRO_OK,
        "finalize is not idempotent");
  char err[512] = {0};
  alouette_micro_config config = thermalConfig();
  check(alouetteMicroCreate(&config, selfComm(), err, sizeof err) ==
            nullptr,
        "create after finalize was accepted");
  check(contains(std::string(err), "not initialized"),
        std::string("the post-finalize create refusal lacks its reason: ") +
            err);
  check(alouetteMicroInit() == AL_MICRO_ERUNTIME,
        "init after an owned teardown was not refused");
  check(alouetteMicroLastError(nullptr, err, sizeof err) ==
            AL_MICRO_EINVAL,
        "last_error on a NULL handle was not refused");
  alouetteMicroDestroy(nullptr);  // documented no-op

  // The host's teardown: our finalize left the host's MPI alone.
  MPI_Finalize();

  if (g_failures == 0) {
    std::printf(
        "PASS: the S0 C ABI contract (thermal response, seed/clock "
        "determinism, refusals, ordered lifecycle)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: the S0 C ABI contract (%d checks)\n",
               g_failures);
  return 1;
}
