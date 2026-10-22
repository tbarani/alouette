// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file alouette_micro.h
 * \brief The S0 C ABI between a macro driver (SLOTH) and the alouette micro
 *        solver: opaque handles, POD state, error returns, no C++ ABI.
 * \author Tommaso Barani
 *
 * WHY A C ABI. The coupling calls alouette as the micro solver at the
 * material points of a macro mesh (docs/DESIGN_SLOTH_COUPLING.md). The seam
 * has to survive a compiler or C++-ABI change on either side, so it exposes
 * only POD structs, opaque handles and `extern "C"` functions. No C++ type,
 * no exception and no template crosses it. A thin C++ wrapper on the macro
 * side is the adapter's job.
 *
 * THE FREEZE DISCIPLINE. `ALOUETTE_MICRO_ABI_VERSION` is the ABI integer.
 * The adapter checks it AT CONSTRUCTION, together with the string returned by
 * alouette_micro_version() (the runtime side of the same number), and refuses
 * a mismatch there, not at the first solve. S0 is the last point at which this
 * surface may move; once S0's exit criteria are green the header is FROZEN.
 * After the freeze, ANY change to a struct field, an enum value, a function
 * signature or a documented semantic requires bumping
 * `ALOUETTE_MICRO_ABI_VERSION`; adding a field without the bump is a silent
 * binary-incompatible change, which is exactly what the integer exists to
 * prevent.
 *
 * THE LIFECYCLE IS EXPLICIT AND ORDERED (design section 3.9). The host
 * initializes MPI (and MFEM) FIRST, then calls alouette_micro_init, which
 * brings Kokkos up and takes over nothing the host owns. Every handle is
 * destroyed and alouette_micro_finalize is called BEFORE the host's
 * MPI_Finalize. The order is a contract, not a convenience: MFEM built
 * without exceptions ABORTS if MPI is already up when it initializes, and
 * Kokkos 4.7 cannot be re-initialized after an owned teardown. There is no
 * silent first-use initialization anywhere in this surface.
 *
 * THE THREAD CONTRACT. The surface is single-threaded by contract: every call
 * is made by one thread, and ONE handle per thread. Nothing in this ABI
 * serializes concurrent callers; the thread-safety gate (and the mapping of
 * macro threads onto handles) is design section 3.9's.
 *
 * THE HANDLE OWNS ITS CONFIGURATION. The model name and the parameter array
 * are COPIED at creation, never borrowed from caller storage; the caller may
 * free them as soon as alouette_micro_create returns. The handle also owns
 * every object it builds. IT HOLDS, BUT DOES NOT OWN, THE COMMUNICATOR: the
 * opaque `void*` is stored for the handle's lifetime and passed to the objects
 * built from it, and with the documented MPI_COMM_SELF there is nothing to
 * free. The host owns the communicator's lifetime; the handle never frees it.
 *
 * THE CALLER PLUMBS THE COMMUNICATOR THROUGH BOTH PATHS. A phase-field
 * handle passes its communicator to BOTH the spectral solver constructor AND
 * `Model::set_mpi_comm` (the model's collective refusal guards are separate
 * from the solver's FFT and reduction collectives; docs/DESIGN_SLOTH_COUPLING.md
 * 2.2 and the phase-2 gate record). The handle does both internally, so the
 * adapter cannot forget half of the plumb. S0 handles are SERIAL: one per
 * macro rank, and the adapter passes MPI_COMM_SELF (design 3.9). A
 * multi-rank communicator is refused at creation; the multi-rank-per-micro
 * option is a scaling extension, not v1.
 *
 * WHAT S0 IMPLEMENTS, STATED SO IT IS NOT OVERCLAIMED.
 *   * AL_MICRO_THERMAL is REAL end to end: the M4 thermal cell is built from
 *     the config, `set_microstructure` rebuilds it (the face precompute and
 *     the FFT backend are construction-time; the in-place update is the
 *     recorded S2 optimization), `solve` sweeps the d unit loads and caches
 *     lambda*, `effective` returns the d*d row-major tensor, and `flux`
 *     applies lambda* to the macro gradient. `advance` is a named refusal:
 *     this kind carries no phase field.
 *   * AL_MICRO_PHASE_FIELD is real for the T0 clock: `advance` performs
 *     n_sub substeps of `Delta_tau = clock_scale * dt` through
 *     `set_dt` + `set_substeps` + `step` (never a naked `advance`), the
 *     fields are seeded deterministically from the config seed, and
 *     `field`/`save`/`load` use the solver's own paths. The FissionGas model
 *     is selected by the name `fission_gas`; every other name is resolved in
 *     the generated free-energy registry.
 *   * `solve`, `effective` and `flux` on AL_MICRO_PHASE_FIELD are NAMED
 *     REFUSALS: the conductivity map and the rebuild cadence are the S2
 *     scope, not an accidental omission.
 *   * `exchange` is a NAMED REFUSAL on every kind: the Lane F reservoir
 *     exchange is S4 scope. A stored chemical potential therefore drives
 *     nothing in S0, and the header says so rather than leaving it implied.
 *
 * THE THERMAL CONFIGURATION RESERVATION (design amendment
 * docs/DESIGN_SLOTH_COUPLING_TEMPERATURE.md sections 4 and 7). The
 * temperature-dependent cases are selected at construction by a case
 * selector (T0 / T-lambda / T-feedback) and configured by a set of OWNED
 * values that are DOCUMENTED here but deliberately NOT fields of this
 * struct: the case selector; the law identifiers and named parameters
 * (lambda_i_ref, b_i, T_ref, A = Q/R in kelvin); the kelvin/SI conventions
 * and the declared validity interval (the fixture uses [500, 700] K); the
 * property-map identifier (the M6 coexistence-normalized map, VoigtMixture
 * first) together with the coexistence pair that is ALREADY in this struct;
 * `clock_scale`, also already here; the effective-substep cap h_tau_max; the
 * substep policy; and the scheme (the stabilized one-step scheme only; ABM
 * needs a separately verified variable-step contract and is refused).
 *
 * S0 implements T0 ONLY. It adds no speculative field for the reservation:
 * a non-zero macro temperature is REFUSED by
 * alouette_micro_set_macro_state rather than silently ignored, because a
 * silently ignored temperature is a wrong answer that looks plausible. The
 * reservation becomes fields when S3a implements the laws, and that is an
 * ABI BUMP.
 *
 * THE DUAL CLOCKS. The macro clock is seconds and is what
 * `alouette_macro_state::time`/`dt` carry. The micro clock is the solver's
 * own `tau`, stored in the solver, and in S0 `Delta_tau = clock_scale * dt`
 * (the amendment's r(T) is identically 1 for T0). The two are validated
 * separately and must not be inferred from one another once r varies.
 *
 * THE FLUX SIGN. `alouette_micro_flux` returns the cell's mean current
 * `<J> = lambda* . E` in the M4 positive-conductivity-times-load convention.
 * The physical Fourier flux is `q = -lambda* . grad T`; the sign flip belongs
 * to the adapter, and keeping the two named differently avoids the recorded
 * convention trap.
 *
 * UNITS. Lane T is SI: lambda in W/(m K), lengths in m, the gradient in K/m,
 * the clock in s. The interface performs no conversion; the adapter owns any
 * unit mapping (design 3.8).
 */
#ifndef ALOUETTE_COUPLING_ALOUETTE_MICRO_H
#define ALOUETTE_COUPLING_ALOUETTE_MICRO_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * \brief The ABI integer. Bump it on ANY change to this surface after the
 *        S0 freeze; the adapter compares it at construction.
 */
#define ALOUETTE_MICRO_ABI_VERSION 1

/**
 * \brief The success code returned by every int-returning function.
 */
#define AL_MICRO_OK 0
/**
 * \brief A caller-supplied value, shape, name or configuration was refused.
 */
#define AL_MICRO_EINVAL 1
/**
 * \brief The handle's state does not permit the call: the wrong kind, a
 *        missing macro state, no completed solve, a terminal handle, or one of
 *        the NAMED SCOPE refusals this surface maps here -- the S2 response
 *        queries (`solve`/`effective`/`flux`) on the phase-field kind, the
 *        T-lambda/T-feedback thermal laws selected by a non-zero macro
 *        temperature, and the S4/Lane-F `exchange`.
 */
#define AL_MICRO_ESTATE 2
/**
 * \brief The runtime is not usable (never initialized, finalized, or the host
 *        tore MPI down), or a collective/model failure surfaced.
 */
#define AL_MICRO_ERUNTIME 3
/**
 * \brief An unexpected failure crossed the ABI. The message is in
 *        alouette_micro_last_error; the handle is terminal.
 */
#define AL_MICRO_EINTERNAL 4

/**
 * \brief The thermal FE2 kind: the M4 steady scalar cell, a real cell solve.
 */
#define AL_MICRO_THERMAL 1
/**
 * \brief The phase-field kind: a generated model or FissionGas, advanced by
 *        the micro clock.
 */
#define AL_MICRO_PHASE_FIELD 2

/**
 * \brief The opaque micro handle. One handle per material point.
 */
typedef struct alouette_micro alouette_micro;

/**
 * \brief The handle's construction-time configuration. The handle COPIES every
 *        pointer member, so the caller owns nothing after create returns.
 */
typedef struct {
  int kind;            /**< AL_MICRO_THERMAL or AL_MICRO_PHASE_FIELD. */
  int dim;             /**< 2 or 3. 2D is a 3D grid with nz = 1. */
  int nx;              /**< The micro grid, in voxels, along x. */
  int ny;              /**< The micro grid, in voxels, along y. */
  int nz;              /**< The micro grid, in voxels, along z. dim 2 requires
                            nz = 1; dim 3 requires nz >= 2. */
  double lx;           /**< The micro cell size along x (m). */
  double ly;           /**< The micro cell size along y (m). */
  double lz;           /**< The micro cell size along z (m). Ignored for
                            dim 2. */
  const char* model;   /**< The free-energy registry name, or `fission_gas`,
                            for AL_MICRO_PHASE_FIELD. NULL or empty for
                            AL_MICRO_THERMAL (which takes no model). */
  const double* parameters; /**< Model-specific parameters (see below). */
  int n_parameters;    /**< AL_MICRO_THERMAL: exactly 2, {lambda_1, lambda_2},
                            both finite and positive; lambda_1 is the uniform
                            default microstructure the cell is built from at
                            create, lambda_2 is the declared second phase
                            value the S2 property map will use.
                            AL_MICRO_PHASE_FIELD: must be 0; the generated
                            declarations bake their parameters and FissionGas
                            uses its own factory set. A non-empty array is
                            refused, not ignored (the S4 quantity-mapping
                            scope). */
  int phases;          /**< The FissionGas lane: the number of order
                            parameters (the bubble plus the grains), 2 to
                            FissionGas::max_phases. Ignored by the thermal
                            kind and by generated models, where it must be
                            non-negative. */
  double coexistence[2]; /**< The phase-field well pair (c1, c2) for the
                            property map. REQUIRED for both kinds and must
                            satisfy c2 > c1: the spinodal pair is (-1, +1),
                            and a raw-field reading is the M3-kernel bug
                            class, so a missing pair (c1 == c2, including the
                            zero-initialized struct) is a LOUD REFUSAL, never
                            a silent default. */
  double clock_scale;  /**< Reference dimensionless micro time per macro
                            second. REQUIRED: finite and > 0. The CH models
                            are nondimensional, so "advance by the macro
                            clock" is undefined without it. */
  unsigned long long seed; /**< The material-point identity. The microstate is
                            seeded deterministically from it, using the GLOBAL
                            cell index rather than a rank-local iteration
                            order, so the response is deterministic and
                            independent of the decomposition. */
  int n_sub;           /**< Micro substeps per advance() (the declared
                            stability budget). Must be >= 1. */
} alouette_micro_config;

/**
 * \brief Everything the micro cell needs from the macro mesh at a material
 *        point, at the macro time `t^n`.
 */
typedef struct {
  double gradient[3];  /**< The macroscopic gradient E (Lane T: grad T), in the
                            cell's units. Must be finite. */
  double temperature;  /**< K. 0 means "unused" (S0 implements T0 only). A
                            non-zero value asks for the T-lambda/T-feedback
                            cases and is REFUSED by set_macro_state (the S3a
                            reservation), never silently ignored. */
  double chemical_potential[2]; /**< AL_MICRO_PHASE_FIELD: the matrix mu_g,
                            mu_v, mapped by the adapter (design 3.8). Stored
                            and validated; the reservoir exchange that would
                            consume them is S4 scope and alouette_micro_exchange
                            names the refusal. */
  double time;         /**< The macro clock (s); finite and >= 0. */
  double dt;           /**< The macro step (s); finite and > 0. The micro
                            advance per call is `clock_scale * dt / n_sub` per
                            substep. */
} alouette_macro_state;

/**
 * \brief Initialize the alouette runtime (Kokkos up; host-owned MPI preserved).
 *
 * Call AFTER the host's MPI_Init (the ordered lifecycle above) and BEFORE any
 * create. The second call before finalize is a no-op. After
 * alouette_micro_finalize this returns AL_MICRO_ERUNTIME: Kokkos cannot be
 * re-initialized in the same process.
 *
 * \return AL_MICRO_OK, or AL_MICRO_ERUNTIME on a dead or unrecoverable
 *         runtime.
 */
int alouette_micro_init(void);

/**
 * \brief Finalize the alouette runtime (only what alouette owns).
 *
 * Every handle must be destroyed first: while one is live this returns
 * AL_MICRO_ESTATE and tears nothing down. Idempotent after a successful call.
 * Never call the host's MPI_Finalize before this.
 *
 * \return AL_MICRO_OK, or AL_MICRO_ESTATE when a handle is still live.
 */
int alouette_micro_finalize(void);

/**
 * \brief Create a micro handle.
 *
 * Validates the whole configuration and builds the kind's objects. On
 * failure returns NULL and writes the reason into `err` (NUL-terminated,
 * truncated to `err_len` - 1). No exception crosses the ABI.
 *
 * \param config   The configuration; copied. Must not be NULL.
 * \param mpi_comm The handle's communicator as the house's opaque `void*`
 *                 (the sanctioned MPI_Comm boundary). NULL means
 *                 Runtime::mpi_comm() (MPI_COMM_WORLD). S0 handles are
 *                 serial: the communicator must have exactly one rank
 *                 (the adapter passes MPI_COMM_SELF).
 * \param err      Caller's message buffer, or NULL.
 * \param err_len  Capacity of `err` in bytes; <= 0 means "no buffer".
 * \return The handle, or NULL on refusal.
 */
alouette_micro* alouette_micro_create(const alouette_micro_config* config,
                                      void* mpi_comm, char* err, int err_len);

/**
 * \brief Replace the microstructure. v1 semantics: REBUILD the cell.
 *
 * The M4 face precompute and the FFT backend are construction-time, so this
 * constructs a new cell and swaps it in only on success (the transactional
 * rule). The in-place update is the recorded S2 optimization, not an S0 API
 * promise.
 *
 * AL_MICRO_THERMAL: `field` is the conductivity field, one value per voxel,
 * finite and positive. AL_MICRO_PHASE_FIELD: `field` is the COMPLETE solver
 * state, `n_fields` blocks of `nz*ny*nx` doubles in field order (the model's
 * layout: non-conserved first, then conserved), each block in C order with x
 * fastest. The micro clock is reset to 0 (this is a re-initialization).
 *
 * \param h      The handle.
 * \param field  The values; must not be NULL. Copied.
 * \param n_dims The number of entries in `dims`: 2 for `{ny, nx}` (one
 *               plane), 3 for `{nz, ny, nx}`. Must equal the config's dim.
 * \param dims   The shape, `n_dims` entries: `{ny, nx}` for dim 2 and
 *               `{nz, ny, nx}` for dim 3, in the (Nz, Ny, Nx) axis order
 *               (z slowest, x fastest), the Python binding's convention.
 *               Note the asymmetry with alouette_micro_field's OUTPUT `dims`,
 *               which is always the three `{nz, ny, nx}`. Must not be NULL.
 * \return AL_MICRO_OK, or a nonzero refusal code with the message in
 *         alouette_micro_last_error. A validated refusal leaves the previous
 *         state intact and the handle usable.
 */
int alouette_micro_set_microstructure(alouette_micro* h, const double* field,
                                     int n_dims, const int* dims);

/**
 * \brief Store and validate the macro state at the current macro time.
 *
 * Validated here, used by the next advance/flux. A refusal stores nothing
 * (the transactional rule), so the previous state remains in force.
 *
 * \param h     The handle.
 * \param state The state to copy; must not be NULL.
 * \return AL_MICRO_OK, or a nonzero refusal code.
 */
int alouette_micro_set_macro_state(alouette_micro* h,
                                   const alouette_macro_state* state);

/**
 * \brief Advance the micro state by the macro interval.
 *
 * AL_MICRO_PHASE_FIELD only. Computes the T0 effective increment
 * `Delta_tau = clock_scale * dt` from the stored macro state, then performs
 * n_sub substeps through the solver's `set_dt` + `set_substeps` + `step`.
 * A failed advance marks the handle TERMINAL: the state may be half-updated,
 * so it is never silently reused.
 *
 * \param h The handle.
 * \return AL_MICRO_OK, or a nonzero refusal code. A model refusal (for
 *         example the FissionGas Q = 0 cell guard) arrives as
 *         AL_MICRO_ESTATE with the model's own message.
 */
int alouette_micro_advance(alouette_micro* h);

/**
 * \brief Solve the steady cell problem (AL_MICRO_THERMAL only).
 *
 * Sweeps the d unit loads, caches the d*d effective conductivity and the
 * mean currents, and makes them available to effective()/flux(). A failed
 * solve marks the handle terminal.
 *
 * \param h The handle.
 * \return AL_MICRO_OK, or a nonzero refusal code.
 */
int alouette_micro_solve(alouette_micro* h);

/**
 * \brief Copy the cached d*d effective conductivity, row major.
 *
 * AL_MICRO_THERMAL only, after a successful solve(). d is 2 for a 2D cell
 * and 3 for a genuinely 3D one; the caller allocates d*d doubles.
 *
 * \param h           The handle.
 * \param lambda_star Output: `lambda_star[i*d + j]`, must not be NULL.
 * \return AL_MICRO_OK, or a nonzero refusal code.
 */
int alouette_micro_effective(alouette_micro* h, double* lambda_star);

/**
 * \brief Compute and copy the mean current `<J> = lambda* . E`.
 *
 * AL_MICRO_THERMAL only, after a successful solve() and a macro state with a
 * gradient. This is the cell's positive-conductivity-times-load convention;
 * the physical Fourier flux carries the opposite sign (see the file header).
 * The first `d` components of `alouette_macro_state::gradient` are used; a
 * non-zero third component is validated for finiteness at set_macro_state and
 * then IGNORED on a 2D handle.
 *
 * \param h    The handle.
 * \param flux Output: d values, must not be NULL.
 * \return AL_MICRO_OK, or a nonzero refusal code.
 */
int alouette_micro_flux(alouette_micro* h, double* flux);

/**
 * \brief Report the gas transfer OUT of the micro cell, per species.
 *
 * Lane F scope. S0 implements no reservoir term, so this is a named refusal
 * on every kind; it never returns a fabricated zero.
 *
 * THE SIGN CONVENTION (design section 5.3), recorded before the freeze so it
 * never costs an ABI bump: this function reports the transfer OUT of the micro
 * RVE. The micro's inventory balance carries MINUS this quantity, and the
 * macro's inventory equation carries PLUS it, volume-weighted by the
 * RVE-to-material-point volume ratio. The two sides conserve the inventory
 * only as a pair, which is why the sign lives on the contract.
 *
 * \param h        The handle.
 * \param exchange Output: 2 values, must not be NULL.
 * \return A nonzero refusal code (AL_MICRO_ESTATE).
 */
int alouette_micro_exchange(alouette_micro* h, double* exchange);

/**
 * \brief Copy one field of the phase-field solver.
 *
 * AL_MICRO_PHASE_FIELD only. `name` is `u<i>` for the evolved field `i` (the
 * model's layout, non-conserved first), or a derived-field name the model
 * answers to (for FissionGas, `mu_g`, `mu_v`, `chi_g`, `chi_v`, `h`, `rho_g`,
 * `rho_v`). A derived-field call is COLLECTIVE on the handle's communicator,
 * exactly like the model's own contract; with the S0 serial handle that is
 * MPI_COMM_SELF.
 *
 * \param h    The handle.
 * \param name The field name; must not be NULL.
 * \param data Output: nz*ny*nx doubles in C order with x fastest; must not
 *             be NULL.
 * \param dims Output: three ints, filled with {nz, ny, nx}; must not be NULL.
 * \return AL_MICRO_OK, or a nonzero refusal code (including an unknown name).
 */
int alouette_micro_field(alouette_micro* h, const char* name, double* data,
                         int* dims);

/**
 * \brief Save the handle's state to an HDF5 checkpoint.
 *
 * AL_MICRO_PHASE_FIELD only (the solver's checkpoint path). Collective on the
 * handle's communicator; with the S0 serial handle that is MPI_COMM_SELF.
 * The thermal kind has no checkpoint in S0 and refuses.
 *
 * \param h    The handle.
 * \param path The HDF5 file; must not be NULL or empty.
 * \return AL_MICRO_OK, or a nonzero refusal code.
 */
int alouette_micro_save(alouette_micro* h, const char* path);

/**
 * \brief Restore the handle's state from an HDF5 checkpoint.
 *
 * AL_MICRO_PHASE_FIELD only. The solver's restore is transactional: a
 * rejected file leaves the live fields byte-identical. Collective on the
 * handle's communicator.
 *
 * \param h    The handle.
 * \param path The HDF5 file written by alouette_micro_save.
 * \return AL_MICRO_OK, or a nonzero refusal code.
 */
int alouette_micro_load(alouette_micro* h, const char* path);

/**
 * \brief Copy the last refusal message recorded on the handle.
 *
 * The message is NUL-terminated and truncated to `err_len` - 1. An empty
 * string means no refusal has been recorded yet. Reading the message never
 * changes the state.
 *
 * \param h       The handle; NULL is refused with AL_MICRO_EINVAL.
 * \param err     Caller's buffer, or NULL to query nothing.
 * \param err_len Capacity of `err` in bytes.
 * \return AL_MICRO_OK, or AL_MICRO_EINVAL on a NULL handle.
 */
int alouette_micro_last_error(alouette_micro* h, char* err, int err_len);

/**
 * \brief Destroy a handle. NULL is a no-op.
 *
 * Must be called before alouette_micro_finalize; the handle owns its model,
 * solver/cell and copied configuration. It HOLDS, but does not own, the
 * host's communicator (see the file header): nothing is freed for it.
 *
 * \param h The handle to destroy.
 */
void alouette_micro_destroy(alouette_micro* h);

/**
 * \brief The runtime ABI version string.
 *
 * Returns `alouette-micro/1` for ABI integer 1. The adapter compares it with
 * `ALOUETTE_MICRO_ABI_VERSION` at construction and refuses a mismatch there.
 *
 * \return A static NUL-terminated string; never NULL.
 */
const char* alouette_micro_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* ALOUETTE_COUPLING_ALOUETTE_MICRO_H */
