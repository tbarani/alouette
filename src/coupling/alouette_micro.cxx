// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file alouette_micro.cxx
 * \brief The S0 implementation of the C ABI declared in alouette_micro.h: one
 *        opaque handle per material point, no C++ type and no exception across
 *        the seam.
 * \author Tommaso Barani
 *
 * WHY THE IMPLEMENTATION IS SHAPED THIS WAY. The header is the contract; this
 * file exists to make every one of its promises true with as little machinery
 * as possible. Four decisions carry the weight.
 *
 * 1. THE ERROR PROTOCOL IS FLAT. Every int-returning function catches every
 *    exception before returning, records the message on the handle and maps
 *    the failure onto one of the five documented codes. A caller therefore
 *    never sees a C++ exception, and the adapter never has to know which part
 *    of alouette threw. The mapping is deliberate: EINVAL for a caller-shaped
 *    value/shape/name, ESTATE for a state/kind/terminal refusal (including
 *    every named S0 scope refusal), ERUNTIME for a dead runtime or a solver
 *    failure, EINTERNAL for a failure that crossed the ABI unexpectedly.
 *
 * 2. THE HANDLE OWNS EVERYTHING IT NEEDS. The model name and parameter array
 *    are copied at creation, the communicator is resolved once, and the
 *    phase-field handle owns BOTH its model and its solver. The model is
 *    declared before the solver so it outlives it: the solver borrows the
 *    model as a `const Model*`.
 *
 * 3. BOTH COMMUNICATOR PLUMBS HAPPEN HERE, ONCE. The phase-field handle
 *    passes its communicator to `Model::set_mpi_comm` AND to the solver
 *    constructor. The FissionGas refusal guards are collectives on the
 *    MODEL's communicator, separate from the solver's FFT and reduction
 *    collectives; plumbing only the solver would leave the guards reducing
 *    over MPI_COMM_WORLD inside a SELF-comm solver (docs/DESIGN_SLOTH_COUPLING.md
 *    2.2 and the phase-2 gate record). The adapter cannot forget half the
 *    plumb because the handle performs both.
 *
 * 4. THE STATE MACHINE IS EXPLICIT. A handle that failed a mutating operation
 *    is TERMINAL: `advance`/`solve` may have half-updated the state, so the
 *    handle refuses further use rather than serving a mixture. The FIRST
 *    failure's message is preserved verbatim (a later call returns ESTATE
 *    without clobbering it), because the root cause is what the adapter needs
 *    to report. A *validated* refusal (bad shape, bad macro state) stores
 *    nothing and leaves the handle usable, the transactional rule the
 *    M4/M5 cells already follow.
 *
 * THE PHASE-FIELD SEED. `create` seeds the state deterministically from
 * `config.seed` and the GLOBAL cell index, using splitmix64 over
 * (seed, cell, field). The order parameters start at zero; the conserved
 * fields start at the coexistence mean with a 5 %-of-half-range perturbation.
 * The global index (rather than a rank-local iteration order) is what makes
 * the same material point reproduce the same microstate whatever the
 * decomposition, and it is also the state the FissionGas Q = 0 refusal needs.
 *
 * THE THERMAL REBUILD. `set_microstructure` constructs a NEW ThermalCell and
 * swaps it in only on success. The M4 cell's face precompute and FFT backend
 * are construction-time, so an in-place update is the recorded S2 optimization
 * and not an S0 API promise. The cached lambda* and the "solved" flag are
 * invalidated by every rebuild: a stale response would be a wrong answer that
 * looks plausible.
 */
#include "alouette/coupling/alouette_micro.h"

#include "alouette/core/Field.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/SpectralGrid.h"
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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/**
 * \brief The thermal cell solve's iteration budget.
 *
 * The M4 gates measure convergence in a few hundred iterations at contrast
 * 1e4 (297 for the recorded case); 2000 is the same headroom the m4 entries
 * use. A cell that exhausts it is reported as a failed solve, never as a
 * converged one.
 */
constexpr int kThermalSolveMaxIter = 2000;
/**
 * \brief The thermal cell solve's convergence tolerance on Willot's eta_1.
 *
 * The M4 gates' tolerance. The stopping monitor is dimensionless, so the value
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
  /// The thermal cell's dimensionality: 2 for a 2D cell, 3 for a 3D one.
  int d{0};
  /// True after a completed solve sweep; `effective`/`flux` require it.
  bool has_solution{false};
  /// The cached effective conductivity, row-major with stride 3 (`i * 3 + j`).
  double lambda_star[9]{};
  /// The last recorded refusal message (the first failure is preserved).
  std::string last_error;
};

namespace {

/**
 * \brief Copy a message into a caller's fixed-size buffer, NUL-terminated.
 * \param out    The caller's buffer, or NULL.
 * \param length Capacity in bytes; a non-positive value writes nothing.
 * \param text   The message to copy (truncated to `length - 1` bytes).
 */
void write_c_string(char* out, int length, const std::string& text) {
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
int refuse(alouette_micro* handle, int code, const std::string& message) {
  if (handle != nullptr) {
    handle->last_error = message;
  }
  return code;
}

/**
 * \brief Record an internal failure, mark the handle terminal and return
 *        AL_MICRO_EINTERNAL.
 * \param handle  The handle, or NULL.
 * \param message The message to record.
 * \return AL_MICRO_EINTERNAL.
 */
int refuse_internal(alouette_micro* handle, const std::string& message) {
  if (handle != nullptr) {
    handle->last_error = message;
    handle->terminal = true;
  }
  return AL_MICRO_EINTERNAL;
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
  return std::string();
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
  handle.solver = std::make_unique<alouette::StabilizedSemiImplicit>(
      make_grid(config), *model, kInitialPhaseFieldDt, handle.mpi_comm);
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
  if (g_state == kStateFinalized) {
    // Kokkos 4.7 cannot be re-initialised, and a second MPI_Init after an
    // owned MPI_Finalize is erroneous: the refusal is the contract, not a
    // limitation to work around.
    return AL_MICRO_ERUNTIME;
  }
  if (g_state == kStateLive) {
    return alouette::Runtime::usable() ? AL_MICRO_OK : AL_MICRO_ERUNTIME;
  }
  try {
    // The no-argument overload: the host owns argc/argv (it has none to lend).
    alouette::Runtime::init();
  } catch (...) {
    // No message surface exists on init; the code carries the fact.
    return AL_MICRO_ERUNTIME;
  }
  if (!alouette::Runtime::usable()) {
    return AL_MICRO_ERUNTIME;
  }
  g_state = kStateLive;
  return AL_MICRO_OK;
}

int alouette_micro_finalize(void) {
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
}

alouette_micro* alouette_micro_create(const alouette_micro_config* config,
                                      void* mpi_comm, char* err, int err_len) {
  auto fail = [err, err_len](const std::string& message) -> alouette_micro* {
    write_c_string(err, err_len, message);
    return nullptr;
  };
  if (config == nullptr) {
    return fail("alouette_micro_create: config must not be NULL");
  }
  if (g_state != kStateLive) {
    return fail(
        "alouette_micro_create: the runtime is not initialized; call "
        "alouette_micro_init after the host's MPI_Init (and never after "
        "alouette_micro_finalize)");
  }
  if (!alouette::Runtime::usable()) {
    // The host may have finalised MPI (or the backend) behind the ABI's back.
    // Without this guard MPI_Comm_size below would be a use-after-finalize
    // instead of a refusal; every other mutating entry point already checks.
    return fail(
        "alouette_micro_create: the runtime is not usable (was MPI or the "
        "backend torn down behind the ABI?)");
  }
  const std::string invalid = validate_config(*config);
  if (!invalid.empty()) {
    return fail("alouette_micro_create: " + invalid);
  }
  void* const comm =
      (mpi_comm != nullptr) ? mpi_comm : alouette::Runtime::mpi_comm();
  int comm_size = 0;
  // The sanctioned MPI_Comm <-> void* boundary, in reverse.
  MPI_Comm_size(reinterpret_cast<MPI_Comm>(comm), &comm_size);
  if (comm_size != 1) {
    return fail(
        "alouette_micro_create: S0 handles are serial: the communicator must "
        "have exactly one rank (the adapter passes MPI_COMM_SELF)");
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
    return fail(
        "alouette_micro_create: a non-standard exception crossed the "
        "model/FFT construction");
  }
  ++g_live_handles;
  write_c_string(err, err_len, "");
  return handle.release();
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
  if (field == nullptr || dims == nullptr) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_set_microstructure: field and dims must not "
                  "be NULL");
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
  const std::size_t total = static_cast<std::size_t>(config.nx) * config.ny *
                            config.nz;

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
          std::string("alouette_micro_set_microstructure: the cell rebuild "
                      "failed: ") +
              error.what());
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
}

int alouette_micro_set_macro_state(alouette_micro* handle,
                                   const alouette_macro_state* state) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (state == nullptr) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_set_macro_state: state must not be NULL");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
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
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_set_macro_state: temperature must be finite");
  }
  if (!std::isfinite(state->time) || state->time < 0.0) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_set_macro_state: time must be finite and >= "
                  "0 (got " +
                      format_double(state->time) + ")");
  }
  if (!std::isfinite(state->dt) || !(state->dt > 0.0)) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_set_macro_state: dt must be positive and "
                  "finite (got " +
                      format_double(state->dt) + ")");
  }
  if (state->temperature != 0.0) {
    // The named S3a refusal: a non-zero temperature selects the
    // T-lambda/T-feedback cases, which S0 does not implement. Ignoring it
    // would be a wrong answer that looks plausible.
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_set_macro_state: a non-zero macro "
                  "temperature selects the T-lambda/T-feedback cases, which S0 "
                  "refuses by design (T0 only; "
                  "docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md sections 4 and 7)");
  }
  handle->macro = *state;
  handle->has_macro = true;
  return AL_MICRO_OK;
}

int alouette_micro_advance(alouette_micro* handle) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_advance: only AL_MICRO_PHASE_FIELD advances "
                  "a phase field; the thermal kind has no phase field to "
                  "advance (it is solved, not integrated)");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  if (!handle->has_macro) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_advance: no macro state; call "
                  "alouette_micro_set_macro_state first");
  }
  if (!alouette::Runtime::usable()) {
    return refuse(handle, AL_MICRO_ERUNTIME,
                  "alouette_micro_advance: the runtime is not usable (was MPI "
                  "or the backend torn down behind the handle?)");
  }
  const double delta_tau =
      handle->config.clock_scale * handle->macro.dt;
  if (!std::isfinite(delta_tau) || !(delta_tau > 0.0)) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_advance: clock_scale * dt is not positive "
                  "and finite (got " +
                      format_double(delta_tau) + ")");
  }
  try {
    // The T0 effective increment, then the declared substep budget: one
    // step() of dt = Delta_tau performs n_sub updates of Delta_tau/n_sub and
    // advances the micro clock by Delta_tau. A naked advance() would bypass
    // the clock and the substep policy.
    handle->solver->set_dt(delta_tau);
    handle->solver->set_substeps(handle->config.n_sub);
    handle->solver->step();
  } catch (const std::exception& error) {
    // A model refusal (the FissionGas Q = 0 guard, for example) arrives with
    // the model's own message, including its SELF-comm "rank 0:" prefix.
    handle->last_error = error.what();
    handle->terminal = true;
    return AL_MICRO_ESTATE;
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_advance: a non-standard exception crossed the step");
  }
  return AL_MICRO_OK;
}

int alouette_micro_solve(alouette_micro* handle) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_THERMAL) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_solve: only AL_MICRO_THERMAL has a steady "
                  "cell problem; the phase-field response queries are the S2 "
                  "scope");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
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
        handle->lambda_star[i * 3 + j] =
            handle->cell->effective(i, j);
      }
    }
  } catch (const std::exception& error) {
    handle->last_error = std::string("alouette_micro_solve: ") + error.what();
    handle->terminal = true;
    handle->has_solution = false;
    return AL_MICRO_ERUNTIME;
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_solve: a non-standard exception crossed the cell "
        "solve");
  }
  handle->has_solution = true;
  return AL_MICRO_OK;
}

int alouette_micro_effective(alouette_micro* handle, double* lambda_star) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_THERMAL) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_effective: only AL_MICRO_THERMAL has an "
                  "effective conductivity");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  if (lambda_star == nullptr) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_effective: the output must not be NULL");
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
}

int alouette_micro_flux(alouette_micro* handle, double* flux) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_THERMAL) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_flux: only AL_MICRO_THERMAL has a mean "
                  "current");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  if (flux == nullptr) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_flux: the output must not be NULL");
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
      sum += handle->lambda_star[i * 3 + j] *
             handle->macro.gradient[j];
    }
    flux[i] = sum;
  }
  return AL_MICRO_OK;
}

int alouette_micro_exchange(alouette_micro* handle, double* exchange) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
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
}

int alouette_micro_field(alouette_micro* handle, const char* name, double* data,
                         int* dims) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_field: only AL_MICRO_PHASE_FIELD carries "
                  "fields (the thermal kind has an effective response, not a "
                  "state)");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  if (name == nullptr || data == nullptr || dims == nullptr) {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_field: name, data and dims must not be NULL");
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
    return refuse(handle, AL_MICRO_ESTATE,
                  std::string("alouette_micro_field: the model refused the "
                              "derived field: ") +
                      error.what());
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
                      "': not an evolved field (`u<i>`) and the model answers "
                      "no derived field by that name");
  }
  export_c_order(derived, data, dims);
  return AL_MICRO_OK;
}

int alouette_micro_save(alouette_micro* handle, const char* path) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_save: the thermal kind has no checkpoint in "
                  "S0; the solver checkpoint is the phase-field path");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  if (path == nullptr || path[0] == '\0') {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_save: path must not be NULL or empty");
  }
  if (!alouette::Runtime::usable()) {
    return refuse(handle, AL_MICRO_ERUNTIME,
                  "alouette_micro_save: the runtime is not usable");
  }
  try {
    handle->solver->save_checkpoint(path);
  } catch (const std::exception& error) {
    return refuse(handle, AL_MICRO_ERUNTIME,
                  std::string("alouette_micro_save: ") + error.what());
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_save: a non-standard exception crossed the checkpoint "
        "write");
  }
  return AL_MICRO_OK;
}

int alouette_micro_load(alouette_micro* handle, const char* path) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (handle->config.kind != AL_MICRO_PHASE_FIELD) {
    return refuse(handle, AL_MICRO_ESTATE,
                  "alouette_micro_load: the thermal kind has no checkpoint in "
                  "S0; the solver checkpoint is the phase-field path");
  }
  if (handle->terminal) {
    return AL_MICRO_ESTATE;
  }
  if (path == nullptr || path[0] == '\0') {
    return refuse(handle, AL_MICRO_EINVAL,
                  "alouette_micro_load: path must not be NULL or empty");
  }
  if (!alouette::Runtime::usable()) {
    return refuse(handle, AL_MICRO_ERUNTIME,
                  "alouette_micro_load: the runtime is not usable");
  }
  try {
    // The solver's restore is transactional: a rejected file leaves the live
    // fields byte-identical, so a refused load does not make the handle
    // terminal.
    handle->solver->load_checkpoint(path);
  } catch (const std::exception& error) {
    return refuse(handle, AL_MICRO_EINVAL,
                  std::string("alouette_micro_load: the checkpoint file was "
                              "refused: ") +
                      error.what());
  } catch (...) {
    return refuse_internal(
        handle,
        "alouette_micro_load: a non-standard exception crossed the checkpoint "
        "read");
  }
  return AL_MICRO_OK;
}

int alouette_micro_last_error(alouette_micro* handle, char* err, int err_len) {
  if (handle == nullptr) {
    return AL_MICRO_EINVAL;
  }
  if (err != nullptr && err_len > 0) {
    write_c_string(err, err_len, handle->last_error);
  }
  return AL_MICRO_OK;
}

void alouette_micro_destroy(alouette_micro* handle) {
  if (handle == nullptr) {
    return;
  }
  if (g_live_handles > 0) {
    --g_live_handles;
  }
  delete handle;
}

const char* alouette_micro_version(void) {
  return "alouette-micro/" AL_MICRO_STRINGIZE(ALOUETTE_MICRO_ABI_VERSION);
}

}  // extern "C"
