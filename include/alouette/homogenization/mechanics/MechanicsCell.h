// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file MechanicsCell.h
 * \brief The M5 solver: the steady tensor cell problem
 *        `div( C(x) : (eps) ) = 0`, `<eps> = E` on a periodic voxel grid.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/core/Anderson.h"
#include "alouette/core/Field.h"
#include "alouette/core/Execution.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/fft/FftBackend.h"
#include "alouette/homogenization/TensorResult.h"
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"

#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace detail { class CellFft; }
namespace homogenization {
namespace mechanics {

/// The sentinel for "derive the reference from the field" (the midpoint of
/// the voxel extremes, Willot's measured direct-scheme optimum -- note D4).
inline constexpr double kAutoMidpoint =
    std::numeric_limits<double>::quiet_NaN();

/// Per-component macroscopic boundary condition type for MechanicsCell.
enum class ComponentBC {
  Strain,  ///< Prescribe macroscopic strain `<eps_a> = target[a]`.
  Stress,  ///< Prescribe macroscopic stress `<sigma_a> = target[a]`.
};

/**
 * \brief Macroscopic strain/stress/mixed boundary condition specification
 *        in TFEL order (xx, yy, zz, xy, xz, yz).
 */
struct MacroLoad {
  /// Per-component control mode (default: all Strain).
  std::array<ComponentBC, kSymComponents> bc = {
      ComponentBC::Strain, ComponentBC::Strain, ComponentBC::Strain,
      ComponentBC::Strain, ComponentBC::Strain, ComponentBC::Strain};
  /// Per-component target value (`E_a` for Strain, `Sigma_a` for Stress).
  std::array<double, kSymComponents> target = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  /**
   * \brief Construct a pure macroscopic strain load.
   * \param E Applied macroscopic strain in TFEL order.
   * \return A MacroLoad with all components Strain-controlled.
   */
  static MacroLoad strain(const std::array<double, kSymComponents>& E) {
    MacroLoad load;
    load.target = E;
    return load;
  }

  /**
   * \brief Construct a pure macroscopic stress load.
   * \param Sigma Applied macroscopic stress in TFEL order.
   * \return A MacroLoad with all components Stress-controlled.
   */
  static MacroLoad stress(const std::array<double, kSymComponents>& Sigma) {
    MacroLoad load;
    load.bc.fill(ComponentBC::Stress);
    load.target = Sigma;
    return load;
  }

  /**
   * \brief Construct a mixed macroscopic strain/stress load.
   * \param bc_in     Per-component control mode (Strain or Stress).
   * \param target_in Per-component target value.
   * \return The configured MacroLoad.
   */
  static MacroLoad mixed(const std::array<ComponentBC, kSymComponents>& bc_in,
                         const std::array<double, kSymComponents>& target_in) {
    MacroLoad load;
    load.bc = bc_in;
    load.target = target_in;
    return load;
  }
};

/**
 * \brief Controls for the matrix-free Newton-Krylov solver in
 *        `MechanicsCell::solveNewton`.
 */
struct NewtonOptions {
  double krylov_rtol = 1e-4;   ///< Relative FGMRES tolerance per Newton step.
  int krylov_max_iter = 60;    ///< Maximum FGMRES iterations per Newton step.
  int krylov_restart = 30;     ///< FGMRES Arnoldi restart dimension.
  bool use_line_search = true; ///< Apply Armijo backtracking on ||F||_2.
  double armijo_c1 = 1e-4;     ///< Armijo sufficient-decrease parameter.
  int max_backtracks = 8;      ///< Maximum Armijo step-halving trials.
};

/**
 * \brief Typed result of a full unit-strain effective-stiffness sweep.
 *
 * Entry \verbatim (ij, kl) = <sigma_ij^(kl)> \endverbatim is row-major in a
 * 6x6 array. Rows are mean stress and columns are unit macroscopic strain,
 * both in TFEL order (xx, yy, zz, xy, xz, yz) with TRUE tensor shear components
 * (never doubled). Thus an isotropic shear-shear diagonal is `2 mu`, and normal-
 *shear rotation factors follow the same true-shear convention as
 * `LocalLaw::stressAndTangent()`. Entries carry stress/strain units relative
 * to the input moduli and unit strain.
 *
 * A 3D sweep has all six columns. A 2D generalized-plane-strain sweep has five
 * columns {xx, yy, xy, xz, yz}; all six stress rows, including the `zz`
 * reaction, are measured, but no `zz` column exists. `hasColumn()` and
 * `operator()` make that reduction explicit; the unused raw `zz` column is zero.
 *
 * \c values is engaged only when every required column converged. A failed or
 * partially attempted sweep returns \c converged == false and no tensor value,
 * so no earlier or partial matrix can be mistaken for a converged result.
 * \c iterations is the sum over attempted columns, \c residual is their
 * maximum monitor value, and \c columns stores evidence indexed by TFEL load
 * component. The stored tensor is an effective secant, not a consistent tangent.
 */
struct StiffnessResult {
  /// Dimensionality of the cell (2 or 3).
  int dimension{0};
  /// True only when all required columns converged and \c values is engaged.
  bool converged{false};
  /// Sum of outer iterations over attempted columns.
  int iterations{0};
  /// Maximum final monitor over attempted columns; infinity if none ran.
  double residual{std::numeric_limits<double>::infinity()};
  /// The kind of the stored effective tensor.
  TensorKind kind{TensorKind::Secant};
  /// Row-major 6x6 secant tensor, engaged only for a fully converged sweep.
  std::optional<std::array<double, 36>> values;
  /// Evidence indexed by TFEL load component, including inactive columns.
  std::array<SolveEvidence, kSymComponents> columns{};

  /**
   * \brief Whether a unit-load column exists in this dimensional reduction.
   * \param component TFEL strain component (0 .. 5).
   * \return True for all six columns in 3D and for all except `zz` in 2D.
   */
  bool hasColumn(int component) const noexcept {
    return component >= 0 && component < kSymComponents &&
           (dimension == 3 || component != 2);
  }

  /**
   * \brief Read one effective-secant entry from a converged result.
   * \param row Mean-stress component in TFEL order (0 .. 5).
   * \param column Applied unit-strain component in TFEL order (0 .. 5).
   * \return The entry \verbatim <sigma_row^(column)> \endverbatim.
   * \throws std::logic_error If the sweep did not fully converge.
   * \throws std::out_of_range If the row is invalid or the column is inactive.
   */
  double operator()(int row, int column) const {
    if (!values.has_value()) {
      throw std::logic_error(
          "StiffnessResult: no converged stiffness tensor is available");
    }
    if (row < 0 || row >= kSymComponents || !hasColumn(column)) {
      throw std::out_of_range(
          "StiffnessResult: component outside the active dimensionality");
    }
    return (*values)[static_cast<std::size_t>(row * kSymComponents + column)];
  }

  /// \brief Whether an effective consistent tangent was computed.
  /// \return Always false; unit-load secants are not consistent tangents.
  bool hasConsistentTangent() const noexcept { return false; }

  /**
   * \brief Report that an effective consistent tangent is unsupported.
   *
   * `solveStiffnessTensor()` measures finite unit-load secants. It does not
   * perturb one accepted state and therefore cannot label its result as a
   * consistent tangent, even when the local law provides a tangent.
   *
   * \param row Unused stress component.
   * \param column Unused strain component.
   * \return Never returns; the effective consistent tangent is unsupported.
   * \throws std::logic_error Always, to prevent secant/tangent confusion.
   */
  double consistentTangent(int row, int column) const {
    (void)row;
    (void)column;
    throw std::logic_error(
        "StiffnessResult: effective consistent tangent is not computed; "
        "values are unit-load secants");
  }
};

/**
 * \brief The M5 solver: the steady tensor cell problem.
 *
 * One solve() writes ONE column of the effective stiffness: for the
 * applied unit strain load along component (kl), meanStress(ij) holds
 * `C*_{ij,kl} = <sigma_ij>`. The caller fills the full matrix by sweeping
 * the loads (setAppliedStrain, solve, read) -- the m4 effective(i, j)
 * semantics, tensorised.
 */
class MechanicsCell {
 public:
  /**
   * \brief Construct with the built-in isotropic law.
   *
   * \param grid           The spectral grid (caller-owned, read-only: the
   *                       global extents are taken from it; the slab layout
   *                       is derived from the backend's inbox, which is
   *                       the only authority on it).
   * \param mpi_comm       The MPI communicator (opaque void*).
   * \param lambda_voxels  The first Lamé coefficient per voxel.
   * \param mu_voxels      The shear modulus per voxel.
   * \param kind           Which Green operator (default WillotHEX1).
   * \param lambda_ref     The reference lambda0; NaN for the midpoint of
   *                       the field's extremes (note D4).
   * \param mu_ref         The reference mu0; NaN for the midpoint.
   * \param use_anderson   Mix with AA(m) on the fixed-point residual.
   * \param fft_kind       Which FFT the backend implements (docs/DESIGN_R2C.md
   *                       A5): `FftKind::R2C` (the default, the Hermitian half
   *                       spectrum along x, spectral buffers `Nx/2+1` wide)
   *                       or `FftKind::C2C` (the full complex spectrum).
   *                       It changes only the transform, the spectral buffer
   *                       sizing and the residual monitor's mode weights.
   * \param execution      Host by default; CUDA runs the fixed point on device.
   * \param transport      Distributed CUDA transpose transport.
   * \throws std::invalid_argument On non-positive extents or a non-finite
   *         explicit reference (caller arguments, decided identically on
   *         every rank).
   * \throws std::runtime_error On a voxel-field slab mismatch, a reference
   *         that is not positive and finite, or a non-physical Lamé value:
   *         these read THIS rank's voxel data, so the refusal is coordinated
   *         through core::collectiveFailure before the next collective
   *         (house rule 9, the 2026-11-09 audit A03) and every rank throws
   *         the first failing rank's message.
   */
  MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                const Field<double>& lambda_voxels,
                const Field<double>& mu_voxels,
                GreenOperatorKind kind = GreenOperatorKind::WillotHEX1,
                double lambda_ref = kAutoMidpoint,
                double mu_ref = kAutoMidpoint,
                bool use_anderson = true,
                FftKind fft_kind = FftKind::R2C,
                ExecutionKind execution = ExecutionKind::Host,
                CudaTransport transport = CudaTransport::Staged);

  /**
   * \brief Construct with an explicit local law (the MGIS path, or a
   *        test-local anisotropic law).
   *
   * The reference medium is REQUIRED here (note D4): a law has no voxel
   * Lamé fields to read a midpoint from. A sensible caller default is
   * the midpoint of the initial elastic tangents.
   *
   * \param grid      The spectral grid (as above).
   * \param mpi_comm  The MPI communicator (opaque void*).
   * \param law       The local law (BORROWED: must outlive the cell).
   * \param kind      Which Green operator.
   * \param lambda_ref The reference lambda0 (must be positive, finite).
   * \param mu_ref    The reference mu0 (must be positive, finite).
   * \param use_anderson Mix with AA(m).
   * \param fft_kind  Which FFT the backend implements (default `R2C`; see the
   *                  (lambda, mu) constructor).
   * \param execution Execution kind; the law must explicitly support it.
   * \param transport Distributed CUDA transpose transport.
   * \throws std::invalid_argument As above, and on non-positive references.
   */
  MechanicsCell(const SpectralGrid& grid, void* mpi_comm, LocalLaw& law,
                GreenOperatorKind kind, double lambda_ref, double mu_ref,
                bool use_anderson = true,
                FftKind fft_kind = FftKind::R2C,
                ExecutionKind execution = ExecutionKind::Host,
                CudaTransport transport = CudaTransport::Staged);
  ~MechanicsCell();
  /// Transfer ownership of the cell workspace.
  MechanicsCell(MechanicsCell&&) noexcept;
  /// \brief Replace the workspace by moving another cell.
  /// \return This cell.
  MechanicsCell& operator=(MechanicsCell&&) noexcept;

  /// The dimensionality (2 or 3).
  int d() const;

  /**
   * \brief The operator kind actually assembled.
   * \return WillotHEX1 or Continuum.
   */
  GreenOperatorKind kind() const { return kind_; }

  /**
   * \brief The reference first Lamé coefficient actually used.
   * \return lambda0 (the midpoint of the voxel extremes unless pinned).
   */
  double lambda0() const { return lambda0_; }
  /**
   * \brief The reference shear modulus actually used.
   * \return mu0 (the midpoint of the voxel extremes unless pinned).
   */
  double mu0() const { return mu0_; }

  /**
   * \brief Set an arbitrary finite macroscopic strain E.
   *
   * In a 2D run (`d() == 2`), `E[2]` must be zero (`eps_zz == 0` is the
   * generalized plane-strain constraint; use `setMacroLoad()` with
   * `ComponentBC::Stress` and `target[2] == 0.0` for plane stress).
   * Resets the iterate to `eps = E` and clears the Anderson history.
   *
   * \param E The applied macroscopic strain, in TFEL order.
   * \throws std::invalid_argument If any component is non-finite, or if
   *         `E[2] != 0.0` in a 2D run.
   */
  void setAppliedStrain(const std::array<double, kSymComponents>& E);

  /**
   * \brief Set an arbitrary finite macroscopic stress Sigma.
   *
   * In a 2D run (`d() == 2`), `Sigma[2]` must be zero (plane stress).
   * Initializes `E_cur = C0^{-1} : Sigma`, resets the iterate to
   * `eps = E_cur`, and clears the Anderson history.
   *
   * \param Sigma The applied macroscopic stress, in TFEL order.
   * \throws std::invalid_argument If any component is non-finite, or if
   *         `Sigma[2] != 0.0` in a 2D run.
   */
  void setAppliedStress(const std::array<double, kSymComponents>& Sigma);

  /**
   * \brief Set an arbitrary finite mixed strain/stress macroscopic load.
   *
   * In a 2D run (`d() == 2`), component `zz` (index 2) must have
   * `target[2] == 0.0` (either `ComponentBC::Strain` for generalized plane
   * strain or `ComponentBC::Stress` for plane stress). Initializes `E_cur`
   * from `target` on Strain components and from `C0_{SS}^{-1} (Sigma_S -
   * C0_{SD} E_D)` on Stress components, resets `eps = E_cur`, and clears
   * the Anderson history.
   *
   * \param load The macroscopic load specification.
   * \throws std::invalid_argument If any target component is non-finite, or
   *         if `target[2] != 0.0` in a 2D run.
   */
  void setMacroLoad(const MacroLoad& load);

  /**
   * \brief Set an arbitrary macroscopic strain for full-field (coupled)
   *        mechanics, optionally warm-starting from the current iterate.
   *
   * Accepts any finite symmetric strain, including all zeros for
   * eigenstrain- or pore-pressure-driven problems. In a 2D run `E[2]` must
   * be zero (generalized plane strain).
   *
   * \param E             The applied macroscopic strain (TFEL order, true
   *                      shear).
   * \param reset_iterate If true, resets the iterate to `eps = E`; if false,
   *                      keeps the current iterate as a warm start (the
   *                      next solve pins `<eps> = E` at its first
   *                      projection). The Anderson history is cleared
   *                      either way.
   * \throws std::invalid_argument If any component is non-finite, or if
   *         `E[2] != 0.0` in a 2D run.
   */
  void setMacroStrain(const std::array<double, kSymComponents>& E,
                      bool reset_iterate = true);

  /**
   * \brief Update the reference isotropic Lamé moduli without rebuilding the
   *        FFT backend.
   *
   * Rebuilds only the Green operator, so evolving phase-field moduli can
   * reuse the existing FFT plans across time steps. Clears the Anderson
   * history.
   *
   * \param lambda_ref New reference first Lamé coefficient (positive, finite).
   * \param mu_ref     New reference shear modulus (positive, finite).
   * \throws std::invalid_argument If either value is not positive and finite.
   */
  void setReferenceModuli(double lambda_ref, double mu_ref);

  /**
   * \brief Inclusive global low corner of this rank's real-space slab.
   * \return `{ox0, oy0, oz0}` from the FFT backend inbox.
   */
  std::array<int, 3> localLow() const;

  /**
   * \brief Inclusive global high corner of this rank's real-space slab.
   * \return `{ox0 + nx - 1, oy0 + ny - 1, oz0 + nz - 1}`.
   */
  std::array<int, 3> localHigh() const;

  /**
   * \brief Run the fixed-point iteration to tolerance.
   *
   * The monitor `eta` measures the divergence of the stress ONLY, and it is
   * evaluated before the projection (the k = 0 mean pin) has acted, so a
   * caller-seeded iterate that is divergence-free but carries a wrong mean
   * or a curl-incompatible mode can satisfy it. The convergence exit is
   * therefore permitted only from the first PROJECTED iterate: a genuinely
   * converged seed costs one extra iteration, and the converged answer is
   * unchanged (the 2026-11-09 audit, A01).
   *
   * On the budget-exhausted return the law is re-evaluated on the returned
   * strain before the means are formed, so `meanStress()` and
   * `meanStrain()` always describe ONE state (the 2026-11-09 audit, A02).
   *
   * \param max_iter Maximum outer iterations.
   * \param eta_tol  Convergence tolerance on the monitor eta
   *                 (dimensionless).
   * \return true if the monitor reached eta_tol within max_iter, from a
   *         projected iterate.
   * \throws std::runtime_error If the constitutive law refuses THIS rank's
   *         strain data; the refusal is coordinated through
   *         core::collectiveFailure before the next collective, so every
   *         rank throws the first failing rank's message (house rule 9, the
   *         2026-11-09 audit A03).
   */
  bool solve(int max_iter, double eta_tol);

  /**
   * \brief Solve every supported unit-strain column and return a typed secant.
   *
   * The cell is reused, but every load resets the iterate and Anderson history
   * through `setAppliedStrain()`. Each column is copied immediately from
   * `meanStress()`; no legacy multi-column storage is read. The call retains no
   * cached tensor. A new call starts with fresh evidence and publishes `values`
   * only after all supported columns converge. On a budget-exhausted column it
   * returns immediately with `converged == false`, disengaged `values`, and
   * evidence for attempted columns only. Exceptions from load setup or solution
   * propagate and no new result is returned.
   *
   * The 3D load order is xx, yy, zz, xy, xz, yz. The 2D generalized-plane-strain
   * load order is xx, yy, xy, xz, yz; `zz` is a measured stress row but not a
   * load column. This is an effective secant sweep, not a consistent-tangent
   * perturbation from one accepted state.
   *
   * \param max_iter Maximum outer iterations for each column.
   * \param eta_tol Convergence tolerance on each column's monitor eta.
   * \return A value snapshot of the full secant and per-column solve evidence.
   * \throws std::invalid_argument If load setup refuses a component.
   * \throws std::runtime_error If a constitutive or cell solve fails.
   */
  StiffnessResult solveStiffnessTensor(int max_iter, double eta_tol) {
    constexpr std::array<int, 5> loads_2d{0, 1, 3, 4, 5};
    StiffnessResult out;
    out.dimension = d_;
    std::array<double, 36> assembled{};
    const int load_count = (d_ == 2) ? 5 : kSymComponents;
    for (int load_index = 0; load_index < load_count; ++load_index) {
      const int component =
          (d_ == 2)
              ? loads_2d[static_cast<std::size_t>(load_index)]
              : load_index;
      std::array<double, kSymComponents> load{};
      load[static_cast<std::size_t>(component)] = 1.0;
      setAppliedStrain(load);

      SolveEvidence evidence;
      evidence.attempted = true;
      evidence.converged = solve(max_iter, eta_tol);
      evidence.iterations = iterations_;
      evidence.residual = residual_;
      out.columns[static_cast<std::size_t>(component)] = evidence;
      out.iterations += evidence.iterations;
      if (load_index == 0 || evidence.residual > out.residual) {
        out.residual = evidence.residual;
      }
      for (int row = 0; row < kSymComponents; ++row) {
        assembled[static_cast<std::size_t>(row * kSymComponents + component)] =
            mean_stress_[static_cast<std::size_t>(row)];
      }
      if (!evidence.converged) {
        return out;
      }
    }
    out.converged = true;
    out.values = assembled;
    return out;
  }

  /**
   * \brief Run the NEWTON iteration on the fixed-point equation.
   *
   * When executing on Host under pure strain boundary conditions and a
   * spatially constant tangent, solves the exact per-mode 6x6 system
   * `(I - Ghat(k) (K - C0)) delta = -F_hat`. Otherwise (heterogeneous tangent,
   * CUDA execution, or stress/mixed boundary conditions), runs matrix-free
   * Newton-Krylov (FGMRES) with Armijo backtracking line search.
   *
   * Requires `law.supportsTangent()`; preserves A01 (projected exit only)
   * and A02 (re-evaluates stress and means on budget exhaustion).
   *
   * \param max_iter Maximum Newton steps.
   * \param eta_tol  Convergence tolerance on the monitor eta.
   * \return true if the monitor reached `eta_tol` within `max_iter`, from a
   *         projected iterate.
   * \throws std::runtime_error If no load was set, the law supports no
   *         tangent, or a constitutive/Krylov/line-search step fails.
   */
  bool solveNewton(int max_iter, double eta_tol);

  /**
   * \brief Run the NEWTON iteration with explicit Krylov / line-search
   *        controls.
   *
   * \param max_iter Maximum Newton steps.
   * \param eta_tol  Convergence tolerance on the monitor eta.
   * \param opts     Krylov and Armijo line-search options.
   * \return true if the monitor reached `eta_tol` within `max_iter`, from a
   *         projected iterate.
   * \throws std::runtime_error If no load was set, the law supports no
   *         tangent, or a constitutive/Krylov/line-search step fails.
   */
  bool solveNewton(int max_iter, double eta_tol, const NewtonOptions& opts);

  /**
   * \brief Number of outer iterations actually run (after the last
   *        solve()).
   *
   * Entering `solve()` or `solveNewton()` resets the count to zero before
   * validation or iteration.
   * \return The iteration count, or zero if the last solve ran no iteration.
   */
  int iterations() const { return iterations_; }

  /**
   * \brief Last monitored eta (after the last solve()).
   *
   * The monitor is the spectral stress divergence (the discrete
   * equilibrium — GreenOperator::residualNorm2Local, ALWAYS with the
   * HEX1 backward physical symbols, kind-independent), normalised by the
   * 6-component L2 norm of the mean stress `<sigma>` — all six stored
   * components, `sigma_zz` included (a reaction, not a zero, in a 2D run)
   * — with M4's zero-guard (`mu0` when the norm vanishes). eta is
   * 1/length-dimensional in the physical bookkeeping (the M4 D6
   * amendment): tolerances are h = 1 numbers, quoted as such.
   *
   * The monitor is measured BEFORE the last projection/update step. On the
   * budget-exhausted return it is therefore NOT the residual of the strain
   * `solve()` returns; the means DO describe the returned state (A02 of the
   * 2026-11-09 audit).
   *
   * Entering `solve()` or `solveNewton()` resets the monitor to positive
   * infinity so a failed or zero-iteration call cannot reuse an earlier residual.
   *
   * \return The convergence monitor's final value, or infinity if none was measured.
   */
  double residual() const { return residual_; }

  /**
   * \brief The effective-stiffness column of the last solve:
   *        `meanStress(ij) = <sigma_ij> = C*_{ij,(kl)}` for the applied
   *        unit load (kl).
   *
   * One solve() writes ONE column; sweep the loads to fill the matrix.
   * Entries of other columns hold whatever an earlier solve left there --
   * stale by design; the sweep overwrites each column. Meaningful after any
   * solve, converged or not: the non-converged return re-evaluates the law
   * on the returned strain, so this mean and meanStrain() always describe
   * the same state (A02 of the 2026-11-09 audit). Globally reduced (house
   * rule 8).
   *
   * \param component The stress component (TFEL order, 0..5).
   * \return The stored mean stress.
   */
  double meanStress(int component) const { return mean_stress_[component]; }

  /**
   * \brief The mean strain `<eps_component>` of the last solve (the k = 0
   *        bookkeeping evidence: it must equal the applied E to roundoff;
   *        the m5.mean_strain check).
   *
   * \param component The strain component (TFEL order, 0..5).
   * \return The globally-reduced mean.
   */
  double meanStrain(int component) const { return mean_strain_[component]; }

  /**
   * \brief Read-only access to the iterate (one strain component).
   * \param component Strain component index in `[0, 5]` (TFEL order).
   * \return Const reference to the component field.
   * \throws std::invalid_argument If `component` is outside `[0, 5]`.
   */
  const Field<double>& strain(int component) const;

  /**
   * \brief Non-const access to the iterate (one strain component), for
   *        initial conditions.
   *
   * The check fixtures deliberately start from a NOISY iterate so a solve
   * must CONVERGE to the answer rather than start on it (the m4
   * noisy-iterate discipline). Write the initial condition BEFORE
   * solve().
   *
   * \param component Strain component index in `[0, 5]` (TFEL order).
   * \return Reference to the component field.
   * \throws std::invalid_argument If `component` is outside `[0, 5]`.
   */
  Field<double>& strain(int component);

  /**
   * \brief Read-only access to the stress field (one component).
   * \param component Stress component index in `[0, 5]` (TFEL order).
   * \return Const reference to the component field.
   * \throws std::invalid_argument If `component` is outside `[0, 5]`.
   */
  const Field<double>& stress(int component) const;

 private:
  // ---- construction-time state ----
  void* mpi_comm_;
  int d_;
  GreenOperatorKind kind_;
  double lambda0_;
  double mu0_;
  /// Physical box lengths (kept to rebuild the Green operator).
  double Lx_, Ly_, Lz_;
  bool use_anderson_;
  MacroLoad load_;
  std::array<double, kSymComponents> E_cur_;
  bool has_load_ = false;
  int nx_, ny_, nz_;
  /// The SPECTRAL buffer extents (the backend's OUTBOX: the real extents for
  /// c2c, `Nx/2+1` along x for r2c). Every complex field is sized from
  /// these; every real field from nx_/ny_/nz_ (docs/DESIGN_R2C.md A2/A3).
  int sx_, sy_, sz_;
  int Nx_, Ny_, Nz_;
  int n_ranks_;
  int my_rank_;

  /// The law (owned when built from the Lamé fields, borrowed otherwise).
  std::unique_ptr<LocalLaw> owned_law_;
  LocalLaw* law_;

  std::unique_ptr<detail::CellFft> fft_;
  std::unique_ptr<GreenOperator> green_op_;

  // Real-space state: the iterate (6), the stress (6), the polarisation
  // (6) -- all local-slab Fields, per component.
  std::vector<Field<double>> eps_;
  std::vector<Field<double>> sigma_;
  std::vector<Field<double>> tau_;

  // Spectral state: eps_hat_ (6), tau_hat_ (6), the correction scratch (6).
  // Sized from the backend's OUTBOX (docs/DESIGN_R2C.md A3).
  std::vector<Field<std::complex<double>>> eps_hat_;
  std::vector<Field<std::complex<double>>> tau_hat_;
  std::vector<Field<std::complex<double>>> corr_hat_;

  // Anderson (optional) + its scratch (the proposed iterate g(x) and the
  // fixed-point residual g(x)-x, per component).
  std::unique_ptr<alouette::core::Anderson> anderson_;
  std::vector<Field<double>> g_eps_;
  std::vector<Field<double>> fp_residual_;

  // ---- post-solve state ----
  int iterations_ = 0;
  double residual_ = 0.0;
  std::array<double, kSymComponents> mean_stress_ = {0};
  std::array<double, kSymComponents> mean_strain_ = {0};

  // Helpers (the M4 ThermalCell structure).
  void assemblePolarisation();               // per-iteration, pointwise
  void applyOperatorWithEMode();          // per-iteration, spectral
  void runFftPair();                        // per-iteration
  void computeMeans();                       // post-solve (Allreduces)

  /**
   * \brief Assemble the elastic polarization field on Host or CUDA.
   * \param nx        Local real-space x extent.
   * \param ny        Local real-space y extent.
   * \param nz        Local real-space z extent.
   * \param lambda0   Reference first Lamé coefficient.
   * \param mu0       Reference shear modulus.
   * \param residency Memory residency of the fields (`Host` or `Cuda`).
   * \param eps       Strain component fields (six TFEL components).
   * \param sigma     Stress component fields (six TFEL components).
   * \param tau       Output polarization component fields (six components).
   */
  static void assembleTauDispatch(int nx, int ny, int nz, double lambda0,
                                    double mu0, FieldResidency residency,
                                    const std::vector<Field<double>>& eps,
                                    const std::vector<Field<double>>& sigma,
                                    std::vector<Field<double>>& tau);

  /**
   * \brief Accumulate local voxel sums of six symmetric tensor components.
   * \param fields    Vector of six component fields.
   * \param residency Memory residency of the fields (`Host` or `Cuda`).
   * \param out       Output array of six local sums.
   */
  static void sumSixFields(const std::vector<Field<double>>& fields,
                             FieldResidency residency,
                             double out[kSymComponents]);
};

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
