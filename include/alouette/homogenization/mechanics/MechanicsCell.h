// SPDX-License-Identifier: GPL-3.0-or-later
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
#include "alouette/homogenization/mechanics/GreenOperator.h"
#include "alouette/homogenization/mechanics/LocalLaw.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

namespace alouette {
namespace detail { class CellFft; }
namespace homogenization {
namespace mechanics {

/// The sentinel for "derive the reference from the field" (the midpoint of
/// the voxel extremes, Willot's measured direct-scheme optimum -- note D4).
inline constexpr double kAutoMidpoint =
    std::numeric_limits<double>::quiet_NaN();

/**
 * \brief The M5 solver: the steady tensor cell problem.
 *
 * One solve() writes ONE column of the effective stiffness: for the
 * applied unit strain load along component (kl), mean_stress(ij) holds
 * `C*_{ij,kl} = <sigma_ij>`. The caller fills the full matrix by sweeping
 * the loads (set_applied_strain, solve, read) -- the m4 effective(i, j)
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
   *         through core::collective_failure before the next collective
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
   * \brief Set the applied macroscopic strain E (a unit load, v1).
   *
   * v1 accepts only unit loads: exactly one component equal to 1.0, the
   * others 0.0. In a 2D run the zz load is refused (eps_zz == 0 is the
   * generalized plane-strain constraint). Resets the iterate to eps = E
   * and the Anderson history.
   *
   * \param E The applied strain; one component 1.0, in the TFEL order.
   * \throws std::invalid_argument If E is not a unit load, or on the zz
   *         load in a 2D run.
   */
  void set_applied_strain(const std::array<double, kSymComponents>& E);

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
   * strain before the means are formed, so `mean_stress()` and
   * `mean_strain()` always describe ONE state (the 2026-11-09 audit, A02).
   *
   * \param max_iter Maximum outer iterations.
   * \param eta_tol  Convergence tolerance on the monitor eta
   *                 (dimensionless).
   * \return true if the monitor reached eta_tol within max_iter, from a
   *         projected iterate.
   * \throws std::runtime_error If the constitutive law refuses THIS rank's
   *         strain data; the refusal is coordinated through
   *         core::collective_failure before the next collective, so every
   *         rank throws the first failing rank's message (house rule 9, the
   *         2026-11-09 audit A03).
   */
  bool solve(int max_iter, double eta_tol);

  /**
   * \brief Run the NEWTON iteration on the fixed-point equation (note D13).
   *
   *   F(eps) = eps - E + G' * ( sigma(eps) - C0 : eps )
   *   J(eps) = I + G' * ( K(eps) - C0 )
   *
   * The v1 Newton is the HOMOGENEOUS driver: the law's tangent must be
   * constant over the slab to a roundoff floor (checked per step, a loud
   * refusal otherwise -- a heterogeneous K makes J a field product, the
   * v2 Newton-Krylov composite driver, note section 9). With K constant
   * the per-mode 6x6 system (I + G_hat(k) (K - C0)) delta = -F_hat is
   * solved exactly, so the convergence is cleanly quadratic from a noisy
   * start (the m5.newton_quadratic check's measurable).
   *
   * Requires law.supports_tangent(); the restart discipline is the law's
   * own s0 (every stress_and_tangent call re-integrates from it).
   *
   * The same two guards as solve(): the convergence exit is permitted only
   * from the first projected iterate (A01 of the 2026-11-09 audit), and the
   * budget-exhausted return re-evaluates the law on the returned strain
   * before the means are formed (A02).
   *
   * \param max_iter Maximum Newton steps.
   * \param eta_tol  Convergence tolerance on the same monitor as solve().
   * \return true if the monitor reached eta_tol within max_iter, from a
   *         projected iterate.
   * \throws std::runtime_error If the law supports no tangent, or its
   *         tangent is not constant over the slab (the v1 scope), or a
   *         constitutive/tangent/Newton-system call refuses THIS rank's data
   *        : those refusals are coordinated through
   *         core::collective_failure, so every rank throws the first failing
   *         rank's message before the next collective (house rule 9, the
   *         2026-11-09 audit A03).
   */
  bool solve_newton(int max_iter, double eta_tol);

  /**
   * \brief Number of outer iterations actually run (after the last
   *        solve()).
   * \return The iteration count.
   */
  int iterations() const { return iterations_; }

  /**
   * \brief Last monitored eta (after the last solve()).
   *
   * The monitor is the spectral stress divergence (the discrete
   * equilibrium — GreenOperator::residual_norm2_local, ALWAYS with the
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
   * \return The convergence monitor's final value.
   */
  double residual() const { return residual_; }

  /**
   * \brief The effective-stiffness column of the last solve:
   *        `mean_stress(ij) = <sigma_ij> = C*_{ij,(kl)}` for the applied
   *        unit load (kl).
   *
   * One solve() writes ONE column; sweep the loads to fill the matrix.
   * Entries of other columns hold whatever an earlier solve left there --
   * stale by design; the sweep overwrites each column. Meaningful after any
   * solve, converged or not: the non-converged return re-evaluates the law
   * on the returned strain, so this mean and mean_strain() always describe
   * the same state (A02 of the 2026-11-09 audit). Globally reduced (house
   * rule 8).
   *
   * \param component The stress component (TFEL order, 0..5).
   * \return The stored mean stress.
   */
  double mean_stress(int component) const { return mean_stress_[component]; }

  /**
   * \brief The mean strain `<eps_component>` of the last solve (the k = 0
   *        bookkeeping evidence: it must equal the applied E to roundoff;
   *        the m5.mean_strain check).
   *
   * \param component The strain component (TFEL order, 0..5).
   * \return The globally-reduced mean.
   */
  double mean_strain(int component) const { return mean_strain_[component]; }

  /**
   * \brief Non-const access to the iterate (one strain component), for
   *        initial conditions.
   *
   * The check fixtures deliberately start from a NOISY iterate so a solve
   * must CONVERGE to the answer rather than start on it (the m4
   * noisy-iterate discipline). Write the initial condition BEFORE
   * solve().
   */
  Field<double>& strain(int component);

 private:
  // ---- construction-time state ----
  void* mpi_comm_;
  int d_;
  GreenOperatorKind kind_;
  double lambda0_;
  double mu0_;
  bool use_anderson_;
  std::array<double, kSymComponents> E_;
  /// The component of the applied unit load (-1 before set_applied_strain).
  int load_component_ = -1;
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
  void assemble_polarisation();               // per-iteration, pointwise
  void apply_operator_with_E_mode();          // per-iteration, spectral
  void run_fft_pair();                        // per-iteration
  void compute_means();                       // post-solve (Allreduces)
};

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
