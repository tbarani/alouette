// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file StabilizedSemiImplicit.h
 * \brief StabilizedSemiImplicit: spectral IMEX time integrator for phase-field models.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Collective.h"
#include "alouette/core/Execution.h"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/fft/SpectralOperators.h"
// Retained for callers relying on CheckpointInfo/CheckpointRestartOptions/writeCheckpoint transitively.
#include "alouette/io/Checkpoint.h"
#include "alouette/models/ExactLinearCompensation.h"
#include "alouette/models/Model.h"
#include "alouette/models/RecoveredPotentialFlux.h"
#include "alouette/time/IntegrationMetadata.h"
#include "alouette/time/WorkloadReport.h"

#include <array>
#include <complex>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {

namespace detail {
class StepOpsBase;
class DeviceStep;
}  // namespace detail

/// Collective diagnostics of one real field.
struct StateDiagnostics {
  double mass{};   ///< Physical integral, or NaN when the field is not finite.
  bool finite{};   ///< True if every cell on the communicator is finite.
};

/// Selectable nonlinear dealiasing / evaluation policy for spectral integrators.
enum class DealiasingPolicy {
  None,       ///< No spectral dealiasing ("none").
  TwoThirds,  ///< Legacy 2/3-rule truncation `|m| <= N/3` ("legacy_two_thirds_v1", default).
  HalfBand,   ///< Strict half-band cubic truncation `4|m| < N` ("half_band_v1").
  Padded      ///< 2x zero-padded pseudospectral evaluation ("padded_2x_v1").
};

/// Collective spectral-energy and tail-resolution diagnostics for one field.
struct SpectralTailDiagnostics {
  double total_energy{0.0};        ///< Parseval mean-square energy `(1/N^2) sum w_k |uhat_k|^2`.
  double ac_energy{0.0};           ///< Fluctuation energy (`k != 0`).
  double tail_energy{0.0};         ///< Energy in top-1/3 modes (`|m| > N/3`).
  double cubic_tail_energy{0.0};   ///< Energy outside half-band (`4|m| >= N`).
  double nyquist_energy{0.0};      ///< Energy on even-grid Nyquist planes.
  double tail_ratio{0.0};          ///< `sqrt(tail_energy / ac_energy)`, or 0 if `ac_energy == 0`.
  double cubic_tail_ratio{0.0};    ///< `sqrt(cubic_tail_energy / ac_energy)`, or 0 if `ac_energy == 0`.
  double nyquist_ratio{0.0};       ///< `sqrt(nyquist_energy / ac_energy)`, or 0 if `ac_energy == 0`.
  double max_tail_amplitude{0.0};  ///< Max `|uhat_k| / N` in the top-1/3 tail band.
  bool finite{true};               ///< Collective finiteness across all ranks.
};

/**
 * \brief Host-staged multistep history payload for solver checkpoints.
 */
struct CheckpointHistoryPayload {
  int hist_len{0};                         ///< Number of valid past Nhat slots.
  double last_h{-1.0};                     ///< Substep size shared by stored slots.
  std::vector<Field<double>> real_slots;   ///< Real-space slots in slot-major (s * n_fields + a) order.
};

/**
 * \brief Stabilized semi-implicit spectral integrator: the DEFAULT scheme and
 *        the base class of the others.
 *
 * One update of size h advances every field by the denominator-implicit,
 * numerator-explicit rule of the file header,
 *
 *   uhat_a^{n+1} = [ (1 + S_a h) uhat_a^n + h * Nhat_a^n ]
 *                  / [ 1 + h (S_a - Lhat_a(k)) ] ,
 *
 * with the 2/3-rule dealiasing applied both to the band-limited state used to
 * evaluate the nonlinearity and to the transformed nonlinear term.
 *
 * SCOPE OF THE 2/3 RULE (A08 of the 2026-11-09 audit). Zeroing every stored
 * mode with `3|m| > N` is exact for a QUADRATIC product: two retained modes
 * reach at most `2N/3`, whose alias sits at `N/3`, outside the retained band.
 * The `a(u) grad v` flux products are quadratic when `a` is linear, so they
 * are covered exactly. The rule is NOT exact Galerkin truncation for a cubic
 * or non-polynomial nonlinearity: three retained modes reach `N`, and the
 * sample-level alias folds straight back into the retained band. A retained
 * mode can therefore acquire cubic content that no continuum term produces
 * (on `N = 24`, `u = cos(7x)` gives `(1/4) cos(21x)`, and `cos(21x)` samples
 * as `cos(3x)`); for non-polynomial terms the filter is a high-wavenumber
 * damper, not a truncation. The measured amplitude is pinned by the
 * `test_dealiasing_alias_pin` check.
 *
 * The class is also the BASE of the other spectral schemes (see
 * time/AdamsBashforthMoulton.h): the step driver is
 *
 *     forwardState() -> computeNhat() -> applyUpdate() -> inverseState()
 *
 * and a subclass overrides applyUpdate and nothing else, so the FFT
 * plumbing, the dealiasing, the source term and the Lyapunov gather are shared
 * rather than duplicated.
 *
 * Ownership: the solver owns its FFT backend (RAII) and copies of the state
 * fields, and it works on a COPY of the grid -- grid() is this rank's
 * authoritative layout. The default Host path and the opt-in CUDA path use
 * the same stage driver; CUDA has no Kokkos-facing public API.
 *
 * FLUX-DIVERGENCE TERMS (audit F02, docs/DESIGN_THERMAL_FLUX_TRANSPORT.md). A
 * model may declare, per field, `hasFlux(a)`: the integrator then evaluates
 * `Model::fluxDensity` once per stage -- from the same band-limited fields
 * the density sees -- and adds `sum_c i k_c FT(J_{a,c})` to that field's
 * explicit term, AFTER the `P_a` multiply of the density path and NOT subject
 * to `P_a`. Unlike the expanded pointwise form `a lap v + grad a . grad v`,
 * this divergence has a k = 0 coefficient of exactly zero on every grid (the
 * symbol vanishes there), so the transport cannot move the total whatever the
 * aliasing in the flux samples. The flux buffers are allocated only when some
 * field opts in, and every model without the hook is byte-identical: no new
 * buffers, no new transforms, no new arithmetic.
 */
class StabilizedSemiImplicit {
 public:
  /**
   * \brief Construct a solver over a copy of `grid`, sized to the model.
   *
   * The FFT backend owns the pencil decomposition and is the only authority
   * on how much data this rank holds; the grid copy is then told where that
   * box sits in the global index space, so every spectral quantity (ksq,
   * L(k), the source term, the 2/3-rule cut) is evaluated at GLOBAL modes --
   * a rank holding local j owns global mode oy0 + j.
   *
   * \param grid  Global box. Copied, so the caller's grid is never
   *              modified; ask grid() for the layout in use.
   * \param model Model to integrate. Must outlive the solver.
   * \param dt    Initial time step.
   * \param mpi_comm Communicator for every collective this solver performs
   *              (the FFT backend, lyapunov(), both checkpoint paths), as the
   *              house's opaque `void*`. `nullptr`, the default, resolves to
   *              Runtime::mpiComm() -- today's world behaviour -- so an
   *              existing caller is unchanged. A serial micro handle passes
   *              MPI_COMM_SELF (docs/DESIGN_SLOTH_COUPLING.md section 3.9).
   *              Resolved ONCE here; a later change of the world communicator
   *              cannot retarget a live solver.
   * \param kind  Transform kind: FftKind::R2C (the default, Hermitian half
   *              spectrum along x) or FftKind::C2C (full complex spectrum,
   *              docs/DESIGN_R2C.md). The spectral buffers are sized from the
   *              backend's outbox, so an r2c solver stores Nx/2+1 spectral
   *              modes per line; the real fields and every result are
   *              unchanged.
   * \throws std::invalid_argument If dt is not positive and finite (NaN and
   *         +inf are refused -- a bare `dt <= 0` test lets both through), if
   *         the model declares no fields, if a field declares hasFlux()
   *         without the model declaring needsGradients() (the flux needs the
   *         derivative view; docs/DESIGN_THERMAL_FLUX_TRANSPORT.md D2), or if
   *         the backend factory refuses the decomposition (the r2c rank
   *         ceiling is min(Ny*Nz, (Nx/2+1)*Nz, (Nx/2+1)*Ny)).
   */
  StabilizedSemiImplicit(const SpectralGrid2D& grid, const Model& model,
                         double dt, void* mpi_comm = nullptr,
                         FftKind kind = FftKind::R2C);

  /**
   * \brief Construct with explicit execution selection.
   * \param grid Global periodic box.
   * \param model Borrowed model (CUDA requires a generated CH/AC companion).
   * \param dt Positive finite time step.
   * \param mpi_comm Solver communicator; nullptr uses Runtime's world.
   * \param kind Real-to-complex half spectrum or full complex spectrum.
   * \param execution Host or opt-in CUDA for the stabilized scheme.
   * \param transport CUDA MPI buffer policy (must be Staged for Host).
   */
  StabilizedSemiImplicit(const SpectralGrid2D& grid, const Model& model,
                         double dt, void* mpi_comm, FftKind kind,
                         ExecutionKind execution, CudaTransport transport = CudaTransport::Staged);
  /// Virtual destructor: the class is a polymorphic base.
  virtual ~StabilizedSemiImplicit();

  /// \return The execution choice resolved at construction.
  ExecutionKind execution() const noexcept {
    return cudaExecution() ? ExecutionKind::Cuda : ExecutionKind::Host;
  }

  /// \return The model being integrated.
  const Model& model() const noexcept { return *model_; }

  /// \return The FFT representation (R2C or C2C).
  FftKind fftKind() const noexcept;

  /**
   * \brief Access reusable operators bound to this solver's live FFT plan.
   *
   * The first call on every rank collectively allocates the Host scratch;
   * subsequent calls reuse it. No additional FFT plan is created.
   *
   * \return Mutable operators whose lifetime is bounded by this solver.
   * \throws std::logic_error If this solver uses Device execution.
   */
  SpectralOperators& spectralOperators();

  /**
   * \brief Read-only access to the live solver spectral operators.
   *
   * The first call has the same collective Host setup as the mutable overload.
   *
   * \return Const operators whose lifetime is bounded by this solver.
   * \throws std::logic_error If this solver uses Device execution.
   */
  const SpectralOperators& spectralOperators() const;

  /// \return The CUDA MPI transport policy resolved at construction.
  CudaTransport cudaTransport() const noexcept { return cuda_transport_; }

  /**
   * \brief Local real-space slab shape `(nx, ny, nz)` on this rank.
   * \return Three local real extents along axes 0, 1, 2.
   */
  std::array<int, 3> localShape() const { return {lnx(), lny(), lnz()}; }

  /**
   * \brief Local spectral outbox shape `(snx, sny, snz)` on this rank.
   * \return Three local spectral extents along axes 0, 1, 2.
   */
  std::array<int, 3> spectralShape() const { return {snx(), sny(), snz()}; }

  /// Deleted: the solver owns its FFT backend, so it is not copyable.
  StabilizedSemiImplicit(const StabilizedSemiImplicit&) = delete;
  /// Deleted: the solver owns its FFT backend, so it is not copy-assignable.
  StabilizedSemiImplicit& operator=(const StabilizedSemiImplicit&) = delete;
  /// Deleted: the solver owns its FFT backend, so it is not movable.
  StabilizedSemiImplicit(StabilizedSemiImplicit&&) = delete;
  /// Deleted: the solver owns its FFT backend, so it is not move-assignable.
  StabilizedSemiImplicit& operator=(StabilizedSemiImplicit&&) = delete;

  /**
   * \brief Number of order-parameter fields carried by the model.
   * \return Field count (non-conserved first, then conserved).
   */
  int nFields() const { return static_cast<int>(u_.size()); }
  /**
   * \brief Current time step.
   * \return dt_, re-read by every update, so it may change mid-run.
   */
  double dt() const { return dt_; }
  /**
   * \brief Current physical time.
   * \return The clock; step() advances it by dt().
   */
  double time() const { return time_; }
  /**
   * \brief Overwrite the clock without advancing the state.
   * \param t New physical time.
   */
  void setTime(double t) { time_ = t; }

  /**
   * \brief Change the time step between steps.
   *
   * The update reads dt at each step, so changing it mid-run is safe; this
   * exists so a caller can mirror an adaptive schedule (the Marlin / PFHub
   * benchmarks use one).
   *
   * \param dt New time step.
   * \throws std::invalid_argument If dt is not positive and finite.
   */
  void setDt(double dt) {
    if (!(dt > 0.0) || !std::isfinite(dt)) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::setDt: dt must be positive and finite");
    }
    dt_ = dt;
  }

  /**
   * \brief Optional substepping, mirroring Marlin's
   *        `spectral_solve_substeps`: each step() advances the clock by dt()
   *        but performs `n` internal updates of dt()/n. Default 1, i.e. off.
   *
   * This is NOT needed for stability -- it is for accuracy when the outer dt is
   * large -- and it is how the Marlin benchmarks are run. With n = 1 the update
   * is bit-identical to before.
   *
   * (The comment here used to call the stabilized scheme "unconditionally
   * stable". It is not, and this project must not claim it: see the numerics
   * section of AGENTS.md -- S weakens the
   * LINEAR damping and damps only the nonlinear term, so it is a heuristic, not
   * a stability switch.)
   *
   * \param n Number of internal updates per step().
   * \throws std::invalid_argument If n < 1.
   */
  void setSubsteps(int n) {
    if (n < 1) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::setSubsteps: n >= 1");
    }
    substeps_ = n;
  }
  /**
   * \brief Number of internal updates each step() performs.
   * \return substeps_ >= 1; 1 means substepping is off.
   */
  int substeps() const { return substeps_; }

  /**
   * \brief Source-derived storage and transform accounting for THIS solver.
   *
   * The report is a preflight, not a timing measurement: it reads the actual
   * buffer extents the constructor allocated and the model's declared
   * capabilities, so it is reproducible and allocates no solver buffers. It
   * covers the solver's own Field storage and transform counts only; heFFTe
   * plans/workspace, MPI buffers, allocator overhead, output/checkpoint
   * staging and model-owned storage are explicitly excluded. See
   * `WorkloadReport.h` and `docs/DESIGN_WORKLOAD_REPORT.md`.
   *
   * \return The report; per-rank fields describe this rank.
   */
  SolverWorkload workloadReport() const;

  /**
   * \brief Mutable access to field `a`, in this rank's local slab.
   *
   * These are the solver's own fields: write them to set the initial state,
   * and read them after a step to inspect it.
   *
   * \param a Field index in 0..nFields()-1.
   * \return The field, in the model's layout.
   * \throws std::out_of_range If a is not a valid field index.
   */
  Field<double>& field(int a) { return u_.at(static_cast<std::size_t>(a)); }
  /**
   * \brief Read-only access to field `a`, in this rank's local slab.
   * \param a Field index in 0..nFields()-1.
   * \return The field, in the model's layout.
   * \throws std::out_of_range If a is not a valid field index.
   */
  const Field<double>& field(int a) const {
    return u_.at(static_cast<std::size_t>(a));
  }

  /**
   * \brief The grid the solver actually uses, i.e. with ox0/oy0 set to this
   *        rank's pencil origin.
   *
   * Callers MUST use this (not their own grid) to learn the decomposition:
   * the constructor works on a copy, so the grid passed in is never
   * modified.
   *
   * \return The solver's authoritative layout.
   */
  const SpectralGrid2D& grid() const { return grid_; }

  /**
   * \brief The communicator this solver uses for every collective.
   *
   * Resolved once at construction; `nullptr` there means `Runtime::mpiComm()`.
   * Exposed so frontends (the Python transfer layer) address the SAME
   * communicator as the solver instead of re-reading the world.
   *
   * \return The opaque `MPI_Comm` (never null).
   */
  void* mpiComm() const noexcept { return mpi_comm_; }

  /**
   * \brief Global index of this rank's local i = 0 cell. Convenience over
   *        grid().
   * \return grid().ox0.
   */
  int localX0() const { return grid_.ox0; }
  /**
   * \brief Global index of this rank's local j = 0 cell. Convenience over
   *        grid().
   * \return grid().oy0.
   */
  int localY0() const { return grid_.oy0; }
  /**
   * \brief Global index of this rank's local k = 0 cell. Convenience over
   *        grid().
   * \return grid().oz0.
   */
  int localZ0() const { return grid_.oz0; }

  /**
   * \brief Advance one step.
   *
   * Calls advance() `substeps()` times with h = dt()/`substeps()` and then
   * advances the clock by dt(). The model's manufactured source (if any) is
   * added at time `time()`. Like advance(), this collectively validates
   * the local fields before the first transform on distributed grids.
   */
  void step();

  /**
   * \brief One update of size `h` at physical time `t`.
   *
   * This is the LOW-LEVEL stage primitive: it advances the state by `h` and
   * does NOT move the clock (`time()` is unchanged afterwards). step() is
   * the clock-advancing entry point: it calls this `substeps()` times with
   * h = dt/substeps and then advances the clock by dt(). A direct caller
   * owns the clock bookkeeping.
   *
   * Not virtual: the scheme-specific part is `applyUpdate`.
   *
   * \param h Length of this update; must be positive and finite.
   * \param t Physical time at which the manufactured source is evaluated.
   *          This is the stage START; the stage END is t + h, and t is handed
   *          on to applyUpdate for schemes that need the endpoint (the ABM
   *          corrector does; see AdamsBashforthMoulton). Must be finite.
   * \throws std::invalid_argument On one rank, for invalid `h` or `t`, a
   *         local shape mismatch, or a read-only evolving field.
   * \throws std::runtime_error On distributed grids if any rank fails
   *         preflight. Preflight refusals precede all transforms and leave
   *         the state and clock untouched.
   */
  void advance(double h, double t);

  /**
   * \brief The declared Lyapunov functional evaluated on the current state.
   *
   * F = integral [ f(u) + sum_a (kappa_a/2) |grad u_a|^2 ] dV. The bulk term
   * is local; the gradient term is evaluated SPECTRALLY, which is exact for
   * the discrete field -- Parseval gives
   * int |grad u|^2 dV = (dV/N) sum_k k^2 |uhat_k|^2 for the backend's
   * unnormalised forward transform -- so there is no O(dx^2) finite-difference
   * error and no wrap-around seam.
   *
   * \warning COLLECTIVE: the two sums are reduced with an MPI_Allreduce over
   *          the solver's communicator, so EVERY rank must call it, including
   *          ranks that own no cells. Calling it from a single rank deadlocks.
   * \return The functional value, independent of the decomposition because the
   *         reduction is global.
   */
  double lyapunov() const;

  /**
   * \brief Compute finite-state status and mass without gathering field data.
   * \param a Field index, the same on all ranks.
   * \return Collective diagnostics over the solver communicator.
   */
  StateDiagnostics stateDiagnostics(int a) const;

  /**
   * \brief Compute collective spectral-energy and tail-resolution diagnostics for field `a`.
   * \param a Field index in `0..nFields()-1`, the same on all ranks.
   * \return Collective Parseval energy, tail bands, ratios, and finiteness flag.
   */
  SpectralTailDiagnostics spectralDiagnostics(int a) const;

  /**
   * \brief Collective checkpoint/restart of the full solver state: every field
   *        and the clock.
   *
   * The file stores the GLOBAL field in canonical order, so a checkpoint
   * written on np ranks restarts on any np. Collective over the solver's
   * communicator -- every rank must call it. See io/Checkpoint.h.
   *
   * \param path HDF5 file to write; created or overwritten.
   * \throws std::invalid_argument If there is nothing to save or the global
   *         extents are invalid.
   * \throws std::runtime_error If the HDF5 write fails.
   */
  void saveCheckpoint(const std::string& path) const;
  /**
   * \brief Collective restore of the fields and the clock from `path`.
   *
   * Strict by default: physics, scheme, filter, orders, dt and substeps must
   * match. Omitted ABM history and unavailable legacy numerical metadata are
   * refused. Use the options overload to explicitly permit supported changes.
   * Collective over the solver's communicator -- every rank must call it.
   *
   * \param path HDF5 file written by saveCheckpoint().
   * \throws std::runtime_error If the file cannot be opened, has an
   *         unsupported format version, or its global extents, domain
   *         lengths, field count or slab shape do not match this solver. A
   *         file holding a DIFFERENT model is refused for the same reason (a
   *         restart into the wrong model would be numerically plausible and
   *         wrong); an empty stored name means the file predates the check
   *         and is accepted.
   */
  virtual void loadCheckpoint(const std::string& path);

  /**
   * \brief Restore with explicit permissions and report accepted numerical changes.
   * \param path HDF5 checkpoint to read collectively.
   * \param options Permissions for changed timestep, omitted history or legacy metadata.
   * \return Stored metadata and flags for accepted changes; caller dt/substeps stay intact.
   * Scheme, filter, orders and physics mismatches cannot be overridden. All checks
   * precede mutation; the history hook runs only after a successful read.
   */
  CheckpointInfo loadCheckpoint(const std::string& path,
                                 const CheckpointRestartOptions& options);

  /**
   * \brief Numerical configuration saved with checkpoints (no history arrays).
   * \return Version-one scheme/filter/dt/substep/history metadata.
   * Subclasses with a different update must override this alongside applyUpdate.
   */
  virtual IntegrationMetadata integrationMetadata() const;

  /// \return Path of the latest successful checkpoint restart, or empty.
  const std::string& restartPath() const noexcept { return restart_path_; }
  /// \return Metadata of the latest successful checkpoint restart.
  const CheckpointInfo& restartInfo() const noexcept { return restart_info_; }
  /// \return Permissions passed to the latest successful checkpoint restart.
  const CheckpointRestartOptions& restartOptions() const noexcept {
    return restart_options_;
  }

  /**
   * \brief Copy the current solver state into Host fields for I/O services.
   * \return One Host-resident field per model component (`u0`, `u1`, ...).
   * \throws std::runtime_error If CUDA fields have active host leases or D2H fails.
   */
  std::vector<Field<double>> stageHostState() const;

  /**
   * \brief Verify live state fields are eligible for transactional restart.
   * \throws std::runtime_error If a CUDA state field holds an active host lease.
   */
  void checkRestartTarget() const;

  /**
   * \brief Transactionally commit Host-staged restart fields, clock and provenance.
   * \param host_fields Host-resident fields matching `nFields()` and `localShape()`.
   * \param time        Simulation time to publish on success.
   * \param path        Source checkpoint path recorded in restart provenance.
   * \param info        Validated checkpoint metadata to record.
   * \param options     Restart permissions used for this load.
   * \throws std::invalid_argument If field counts, shapes or residencies mismatch.
   * \throws std::runtime_error If a CUDA payload contains non-finite values or upload fails.
   */
  void restoreHostState(const std::vector<Field<double>>& host_fields,
                          double time, const std::string& path,
                          const CheckpointInfo& info,
                          const CheckpointRestartOptions& options);

  /**
   * \brief Stage multistep history slots onto Host for checkpoint serialization.
   *
   * Single-step integrators carry no multistep history and return an empty
   * payload. Subclasses with multistep history (AdamsBashforthMoulton) inverse-
   * transform their active history slots into Host-resident real fields without
   * mutating live state.
   *
   * \return Host-staged history payload (empty when no history is active).
   */
  virtual CheckpointHistoryPayload stageCheckpointHistory() const;

  /**
   * \brief Restore multistep history slots from a Host-staged checkpoint payload.
   *
   * Default implementation is a no-op for single-step integrators.
   *
   * \param payload Host-staged history slots read from a checkpoint.
   */
  virtual void restoreCheckpointHistory(const CheckpointHistoryPayload& payload);

  /**
   * \brief Validate and stage multistep history slots without mutating live state.
   *
   * Default implementation is a no-op for single-step integrators.
   *
   * \param payload Host-staged history slots read from a checkpoint.
   */
  virtual void stageCheckpointHistoryRestore(
      const CheckpointHistoryPayload& payload) {
    (void)payload;
  }

  /**
   * \brief Commit previously staged multistep history into live state.
   *
   * Default implementation is a no-op for single-step integrators.
   */
  virtual void commitStagedCheckpointHistory() noexcept {}

  /**
   * \brief Discard previously staged multistep history without mutating live state.
   *
   * Default implementation is a no-op for single-step integrators.
   */
  virtual void discardStagedCheckpointHistory() noexcept {}

  /**
   * \brief Capture multistep history in native spectral layout and residency for trial rollback.
   *
   * Default implementation is a no-op for single-step integrators.
   */
  virtual void captureTrialHistory() {}

  /**
   * \brief Restore captured trial history without a transform or Host staging.
   *
   * Default implementation is a no-op for single-step integrators.
   */
  virtual void restoreTrialHistory() {}

  /**
   * \brief Invalidate any captured trial snapshot, retaining buffers for reuse.
   *
   * Default implementation is a no-op for single-step integrators.
   */
  virtual void discardTrialHistory() noexcept {}

  /** \brief Collectively describe the current resolved solver configuration.
   * \param driver_json Caller-owned context as a JSON object, isolated from facts.
   * \return Version-one JSON with physics, grid, scheme/filter, FFT, per-rank
   *         layout/concurrency, build provenance and latest successful restart.
   * This is a configuration snapshot, not a state archive or execution history.
   */
  std::string runManifest(const std::string& driver_json = "{}") const;

  /** \brief Collectively write a manifest through a rank-zero atomic rename.
   * \param path Destination JSON file; parent directories are created if needed.
   * \param driver_json Caller-owned context as a JSON object.
   * \throws std::runtime_error On coordinated validation or file-write failure.
   */
  void writeRunManifest(const std::string& path,
                          const std::string& driver_json = "{}") const;

  /**
   * \brief Select the nonlinear dealiasing / evaluation policy.
   *
   * Collective over `mpiComm()` when distributed. Selecting
   * `DealiasingPolicy::Padded` lazily allocates a 2x zero-padded FFT context.
   *
   * \param policy New policy (`None`, `TwoThirds`, `HalfBand`, or `Padded`).
   */
  void setDealiasingPolicy(DealiasingPolicy policy);
  /**
   * \brief Active nonlinear dealiasing / evaluation policy.
   * \return The current policy (`DealiasingPolicy::TwoThirds` by default).
   */
  DealiasingPolicy dealiasingPolicy() const noexcept { return dealiasing_policy_; }
  /**
   * \brief Return the canonical persisted metadata name for a dealiasing policy.
   * \param policy Policy enum value.
   * \return `"none"`, `"legacy_two_thirds_v1"`, `"half_band_v1"`, or `"padded_2x_v1"`.
   */
  static std::string dealiasingPolicyName(DealiasingPolicy policy);
  /**
   * \brief Parse a dealiasing policy name or alias.
   * \param name Policy string (`"none"`, `"off"`, `"false"`, `"two_thirds"`,
   *             `"legacy_two_thirds_v1"`, `"half_band"`, `"half_band_v1"`,
   *             `"cubic"`, `"padded"`, or `"padded_2x_v1"`).
   * \return Parsed `DealiasingPolicy` enum value.
   * \throws std::invalid_argument If `name` is not recognized.
   */
  static DealiasingPolicy parseDealiasingPolicy(const std::string& name);

  /**
   * \brief Turn the 2/3-rule dealiasing on or off.
   * \param on True (the default) to select `TwoThirds`; false for `None`.
   */
  void setDealiasing(bool on) {
    setDealiasingPolicy(on ? DealiasingPolicy::TwoThirds : DealiasingPolicy::None);
  }
  /**
   * \brief Whether any dealiasing policy other than `None` is active.
   * \return True when `dealiasingPolicy() != DealiasingPolicy::None`.
   */
  bool dealiasing() const { return dealiasing_policy_ != DealiasingPolicy::None; }

 protected:
  /** \brief Reset omitted multistep history after a successful permitted restart. */
  virtual void resetCheckpointHistory() noexcept;

  /**
   * \brief Bytes the scheme itself allocated beyond the base solver buffers.
   *
   * The base scheme has no history, so this is zero. `AdamsBashforthMoulton`
   * overrides it with its pre-allocated Nhat history and `u^n` copy, which are
   * spectral and therefore not visible in the base's four-buffers-per-field
   * accounting.
   *
   * \return The scheme-owned bytes.
   */
  virtual std::size_t schemeHistoryBytes() const { return 0; }

  // ---- scheme hook -------------------------------------------------------
  /**
   * \brief Turn the current uhat_ (u^n) and nhat_ (N^n) into the next uhat_.
   *
   * Subclasses override this and nothing else. The base implementation is the
   * stabilized rule, per field a,
   *
   *   uhat_a^{n+1} = [ (1 + S_a h) uhat_a^n + h * Nhat_a^n ]
   *                  / [ 1 + h (S_a - Lhat_a) ] ,
   *
   * where S damps the NONLINEAR term only -- the inverse gain on the linear
   * part is -h*lambda/(1 + h*(S + lambda)), which WEAKENS as S grows, so S is
   * a heuristic, not a stability switch. Measured minimum viable S: 0.10 for
   * grain-growth Allen-Cahn; Cahn-Hilliard needs none, since with the exact
   * spectral gradient it is monotone even at S = 0).
   *
   * \param h Length of this update.
   * \param t Physical time at the START of this update (the interval is
   *          [t, t + h]). The base implementation ignores it -- the
   *          manufactured source is already in nhat_ -- but a subclass whose
   *          corrector evaluates time-dependent terms MUST use it for the
   *          stage END: during substeps the outer clock time_ still points at
   *          the outer step's start, and a direct advance(h, t) need not start
   *          at time_ at all (audit F06).
   */
  virtual void applyUpdate(double h, double t);

  // ---- shared spectral plumbing ------------------------------------------
  /**
   * \brief u_ -> uhat_ (forward transform of the state).
   *
   * Safe to hand the LIVE state to the transform: `FftBackend::forward` is
   * read-only on its real input and both backends guarantee it. c2c embeds the
   * reals into its own complex scratch; r2c copies them into an internal real
   * scratch because heFFTe's FFTW r2c executor rewrites the real input it is
   * given whenever no reshape stage intervenes (the np == 1, Ny == Nz == 1
   * line). Pinned by `fft.r2c_input_preserved`.
   */
  void forwardState();
  /**
   * \brief uhat_ -> nhat_ (the explicit spectral term).
   *
   * Band-limited inverse transform, the model's local nonlinear density, its
   * transform, dealiasing and the P_a symbol, plus the manufactured source at
   * time `t`.
   *
   * \param t Physical time at which the manufactured source is evaluated.
   */
  void computeNhat(double t);
  /**
   * \brief Fill grad_/lap_ from the dealiased spectrum in `src_hat`.
   *
   * Called only when the model asked for derivatives. `src_hat` must hold the
   * dealiased transform of the field being differentiated, so the derivatives
   * belong to the same band-limited field the model is shown.
   *
   * \param a       Field index.
   * \param src_hat The dealiased spectrum of field `a`.
   */
  void computeDerivs(int a, const Field<std::complex<double>>& src_hat);
  /**
   * \brief uhat_ -> u_ (inverse transform back to the real state).
   */
  void inverseState();

  /**
   * \brief Apply the 2/3-rule dealiasing to a spectral field, in place.
   *
   * Zeroes the modes with |m| > N/3 on ANY axis, using the GLOBAL index
   * (grid_.ox0 + i, ...) because the rule is about global modes: a
   * local-index-only cut silently collapses everything onto k = 0 at
   * np = Ny. No-op when dealiasing is off.
   *
   * What the cut does and does not cover is stated on the class: it is exact
   * for quadratic products (including the `a(u) grad v` flux products when
   * `a` is linear) and a high-wavenumber damper, not exact truncation, for
   * cubic and non-polynomial nonlinearities.
   *
   * \param f Spectral field to filter; modified in place.
   */
  void applyDealias(Field<std::complex<double>>& f) const;
  /**
   * \brief Non-owning const views over the band-limited real state.
   * \return Reference wrappers over ubl_, in field order; this is what
   *         Model::explicit_rhs consumes.
   */
  ConstFields ublView() const;
  /**
   * \brief Non-owning writable views over the local nonlinear densities.
   * \return Reference wrappers over nloc_, in field order; this is what
   *         Model::explicit_rhs fills.
   */
  Fields nlocView();
  /**
   * \brief Non-owning writable views over the flux densities.
   *
   * The layout is the FULL `nFields() * dim` set, indexed `a * dim + c` (the
   * buffer contract of Model::fluxDensity), with 0-size `(0, 0, 0)`
   * placeholders for non-opting fields so only opting fields allocate
   * `dim * real_bytes`.
   * \return Reference wrappers over flux_, in `a * dim + c` order; empty when
   *         no field declared hasFlux(). This is what Model::fluxDensity
   *         fills.
   */
  Fields fluxView();

  /**
   * \brief Mutable access to the internal execution-space step helper.
   * \return Owning solver's StepOpsBase pointer (non-null after construction).
   */
  detail::StepOpsBase* stepOps() noexcept;
  /**
   * \brief Read-only access to the internal execution-space step helper.
   * \return Owning solver's StepOpsBase pointer (non-null after construction).
   */
  const detail::StepOpsBase* stepOps() const noexcept;

  /**
   * \brief The CUDA step helper, or null on the Host path.
   *
   * Scheme overrides use this to keep their own device buffers resident; the
   * helper is an implementation detail and never escapes the time module.
   *
   * \return The solver's CUDA helper, or nullptr when executing on Host.
   */
  detail::DeviceStep* cudaStep() noexcept;
  /// Whether the solver is executing on the opt-in CUDA path.
  /// \return True when the solver is configured for Device execution.
  bool cudaExecution() const noexcept;

  /**
   * \brief Run a rank-local operation under the distributed CUDA collective guard.
   * \tparam Fn Nullary callable type.
   * \param action Operation name reported if any rank throws.
   * \param local Rank-local callable.
   */
  template <class Fn>
  void cudaGuard(const char* action, Fn&& local) const {
    if (distributed_cuda_) {
      core::collectiveGuard(mpi_comm_, action, std::forward<Fn>(local));
    } else {
      local();
    }
  }

  /**
   * \brief Local extent of the state fields along axis 0.
   * \return nx of this rank's pencil, or 0 if the model has no fields.
   */
  int lnx() const { return u_.empty() ? 0 : u_.front().extent(0); }
  /**
   * \brief Local extent of the state fields along axis 1.
   * \return ny of this rank's pencil, or 0 if the model has no fields.
   */
  int lny() const { return u_.empty() ? 0 : u_.front().extent(1); }
  /**
   * \brief Local extent of the state fields along axis 2.
   * \return nz of this rank's pencil, or 0 if the model has no fields.
   */
  int lnz() const { return u_.empty() ? 0 : u_.front().extent(2); }

  // ---- spectral (outbox) extents -----------------------------------------
  //
  // Every SPECTRAL buffer is sized from the backend's outbox, not from the
  // real-space pencil: under r2c the outbox stores only Nx/2+1 modes along x,
  // so a spectral loop that iterated lnx() would read past the buffer (or,
  // worse, silently transform a truncated spectrum). These helpers answer the
  // spectral question; lnx()/lny()/lnz() answer the real-space one.

  /**
   * \brief Local extent of the SPECTRAL buffers along axis 0.
   * \return nx of this rank's outbox (Nx for c2c, Nx/2+1 for r2c), or 0 if the
   *         model has no fields.
   */
  int snx() const { return uhat_.empty() ? 0 : uhat_.front().extent(0); }
  /**
   * \brief Local extent of the SPECTRAL buffers along axis 1.
   * \return ny of this rank's outbox, or 0 if the model has no fields.
   */
  int sny() const { return uhat_.empty() ? 0 : uhat_.front().extent(1); }
  /**
   * \brief Local extent of the SPECTRAL buffers along axis 2.
   * \return nz of this rank's outbox, or 0 if the model has no fields.
   */
  int snz() const { return uhat_.empty() ? 0 : uhat_.front().extent(2); }

  /// Copy of the caller's grid, with ox0/oy0/oz0 set to this rank's SPECTRAL
  /// origin (the backend's outbox low corner, which equals the pencil origin
  /// because x is never split) -- the authoritative layout (see grid()).
  SpectralGrid2D grid_;
  /// Model being integrated (non-owning; must outlive the solver).
  const Model* model_{nullptr};
  /// The model's optional exact all-modes linear compensation capability,
  /// cast ONCE in the constructor; nullptr when the model does not provide
  /// it. The capability is an interface independent of Model, so Model's
  /// vtable is unchanged and older plugin binaries stay loadable.
  const ExactLinearCompensation* exact_linear_{nullptr};
  /// The model's optional full-stage recovered-potential flux capability, cast
  /// ONCE in the constructor; nullptr when the model does not provide it
  /// (independent interface: Model's vtable is unchanged).
  const RecoveredPotentialFlux* recovered_flux_{nullptr};
  /// Per-field derived-potential name for the recovered flux; empty when the
  /// field does not opt in. Allocated only for recovered-potential models.
  std::vector<std::string> recovered_potential_name_;
  /// Current time step, re-read by every update.
  double dt_{0.0};
  /// Internal updates per step(); 1 means substepping is off.
  int substeps_{1};
  /// Physical time of the current state; advanced by dt() per step().
  double time_{0.0};
  /// Latest successful load only; refused reads do not replace this record.
  CheckpointInfo restart_info_;
  /// Permissions supplied to the latest successful checkpoint load.
  CheckpointRestartOptions restart_options_;
  /// Empty until a checkpoint has been loaded successfully.
  std::string restart_path_;
  /// Active nonlinear dealiasing / evaluation policy.
  DealiasingPolicy dealiasing_policy_{DealiasingPolicy::TwoThirds};
  /// Whether any dealiasing policy other than `None` is active.
  bool dealias_{true};

  /// Communicator used by EVERY collective this solver performs -- the FFT
  /// backend, lyapunov() and both checkpoint paths. Resolved ONCE in the
  /// constructor: `nullptr` there means Runtime::mpiComm(), so the default
  /// path is the pinned world behaviour. A micro handle passes MPI_COMM_SELF
  /// (docs/DESIGN_SLOTH_COUPLING.md section 3.9); the opaque `void*` keeps
  /// mpi.h out of this header.
  void* mpi_comm_{nullptr};

  /// Current real state, one slab per field.
  std::vector<Field<double>> u_;
  /// Band-limited copies (nonlinear), what the model's nonlinearity sees.
  std::vector<Field<double>> ubl_;
  /// Local densities, what the model's nonlinearity writes.
  std::vector<Field<double>> nloc_;
  /// Flux densities J_{a * dim + c} for the fields that declare hasFlux();
  /// EMPTY when none does, so the non-opting path allocates nothing. See
  /// Model::has_flux and Model::fluxDensity.
  std::vector<Field<double>> flux_;
  /// Whether the model asked for gradients (Model::needs_gradients).
  bool need_derivs_{false};
  /// grad[a * dim + c] = d u_a / d x_c, of the BAND-LIMITED u the model sees.
  std::vector<Field<double>> grad_;
  /// lap[a] = lap u_a, same source.
  std::vector<Field<double>> lap_;
  /// Non-owning views handed to the model; rebuilt after grad_/lap_ are sized.
  FieldDerivatives derivs_;
  /// Manufactured source scratch.
  std::vector<Field<double>> src_;
  /// Forward transform of u. Spectral: sized from the backend's outbox.
  std::vector<Field<std::complex<double>>> uhat_;
  /// Explicit term (spectral), built by computeNhat(). Outbox-sized.
  std::vector<Field<std::complex<double>>> nhat_;
  /// Linear symbol Lhat_a(k), evaluated at this rank's GLOBAL modes.
  /// Outbox-sized (the model writes it over the buffer's own extents).
  std::vector<Field<std::complex<double>>> Lhat_;
  /// Nonlinear symbol P_a(k), applied to the transform of n_a. Outbox-sized.
  std::vector<Field<std::complex<double>>> Phat_;

  /// Scratch spectral buffer (owned; Field has no default constructor, so
  /// these are heap-allocated after the grid is known). Outbox-sized: holds
  /// the band-limited spectrum, the transformed flux components and the
  /// transformed manufactured source.
  std::unique_ptr<Field<std::complex<double>>> work_hat_;
  /// Second scratch spectral buffer: the inverse-transform input of
  /// computeDerivs (laplacian and gradient symbols applied to src_hat before
  /// the backward transform). Outbox-sized, because it is a spectral buffer.
  std::unique_ptr<Field<std::complex<double>>> in_cplx_;
  /// Per-field stabilization constant S_a (see Model::stabilization).
  std::vector<double> S_;
  /// Per-field capabilities queried once at construction (Model::fieldCapabilities).
  std::vector<FieldCapabilities> caps_;

  /// Spectral complex field alias for subclass transforms.
  using Spectrum = Field<std::complex<double>>;
  /**
   * \brief Transform real field `in` into spectral `out` (Host or CUDA, read-only on `in`).
   * \param in  Real-space input field.
   * \param out Spectral output field.
   */
  void forward(const Field<double>& in, Spectrum& out) const;
  /**
   * \brief Transform spectral field `in` into real `out` (Host or CUDA).
   * \param in  Spectral input field.
   * \param out Real-space output field.
   */
  void inverse(const Spectrum& in, Field<double>& out) const;

 private:
  mutable std::unique_ptr<detail::StepOpsBase> step_ops_;
  /// Lazily allocated 2x zero-padded FFT context; destroyed before step_ops_.
  struct PaddedContext;
  std::unique_ptr<PaddedContext> padded_ctx_;
  void ensurePaddedContext();
  std::size_t paddedBytes() const;
  void computeNhatPadded(double t);
  void addManufacturedSource(double t);
  /// Lazy Host-only facade bound to step_ops_->fft; destroyed before step_ops_.
  mutable std::unique_ptr<SpectralOperators> spectral_operators_;
  /// Collectively initialize the lazy facade on first public access.
  void ensureSpectralOperators() const;
  CudaTransport cuda_transport_ = CudaTransport::Staged;
  bool distributed_cuda_ = false;

  /**
   * \brief Lazily allocate the scratch for the spectral Lyapunov evaluation:
   *        the bulk density (real, inbox-sized) and one transform buffer
   *        (spectral, outbox-sized).
   *
   * Kept mutable because lyapunov() is logically const.
   */
  void ensureLyapunovScratch() const;

  /// Bulk density scratch for lyapunov() (mutable: logically const).
  /// Real-space, so sized from the inbox.
  mutable std::unique_ptr<Field<double>> lyap_bulk_;
  /// Spectral scratch for the gradient-energy sum in lyapunov(): the forward
  /// transform of each field, outbox-sized.
  mutable std::unique_ptr<Field<std::complex<double>>> lyap_hat_;
};

}  // namespace alouette
