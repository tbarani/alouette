// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file DeviceStep.h
 * \brief Internal portable Kokkos step operations and spectral metadata for the stabilized step.
 * \author Tommaso Barani
 */
#pragma once

#include "alouette/fft/FieldFft.h"
#include "alouette/fft/SpectralOperators.h"
#include "core/ExecSpace.h"
#include "equations/KernelDescriptors.h"
#include "models/DeviceThermodynamics.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

namespace alouette::detail {

/// Rank-local spectral L2 error and norm sums produced by an IMEX-BDF2 stage.
struct ImexErrorReduction {
  double err_sq{0.0};  ///< Hermitian-weighted sum of |u_high - u_low|^2.
  double new_sq{0.0};  ///< Hermitian-weighted sum of |u_high|^2.
  double old_sq{0.0};  ///< Hermitian-weighted sum of |u_old|^2.
  bool finite{true};   ///< True if every updated spectral entry on this rank is finite.
};

/// Rank-local Hermitian-weighted spectral energy and tail diagnostics.
struct SpectralTailReduction {
  double total_sq{0.0};       ///< Hermitian-weighted sum of |uhat|^2.
  double ac_sq{0.0};          ///< Hermitian-weighted sum of |uhat|^2 for k != 0.
  double tail_sq{0.0};        ///< Hermitian-weighted sum of |uhat|^2 outside 2/3 band.
  double cubic_tail_sq{0.0};  ///< Hermitian-weighted sum of |uhat|^2 outside half-band.
  double nyquist_sq{0.0};     ///< Hermitian-weighted sum of |uhat|^2 on even-grid Nyquist planes.
  double max_tail_mag{0.0};   ///< Max |uhat| in the top-third tail band.
  bool finite{true};          ///< True if all local spectral entries are finite.
};

/// Abstract execution-space spectral operations and cached metadata for the stabilized step.
class StepOpsBase {
 public:
  using Real = Field<double>;                    ///< Real field.
  using Spectrum = Field<std::complex<double>>;  ///< Spectral complex field.

  virtual ~StepOpsBase() = default;

  std::optional<DeviceThermodynamics> model;  ///< Device hooks on Device; empty on Host.
  mutable FieldFft fft;                       ///< Periodic FFT, also used by const diagnostics.
  const bool hermitian;                       ///< True for the half spectrum along x.
  bool distributed{false};                    ///< Step preflight must coordinate across ranks.
  bool has_energy{true};                      ///< False when model declares EnergyPolicy::None.
  bool use_grouped_density{false};            ///< True for assembled grouped-density execution.
  std::vector<ReactionGroupPackPod> density_groups;  ///< Lowered density groups in canonical order.
  std::vector<BulkLawPod> bulk_laws;  ///< Lowered bulk free-energy laws declared once per system.
  bool distributed_gp{false};  ///< Coordinate constitutive failures before collective transforms.
  std::vector<BoundScalarExprPod> derived_exprs;  ///< Ordered stage derived definitions.
  unsigned stage_derived_mask{0};  ///< Derived slots needed by density groups.
  std::vector<Field<double>> derived_scratch;  ///< Reused pointwise stage slabs.
  std::vector<Field<double>> barrier_sum_scratch;  ///< Lazily allocated \verbatim sum_j eta_j^2 \endverbatim slabs for multi-phase barriers.
  std::vector<TransportPod> transport_terms;  ///< Ordered flux addends (assembled path).
  double transport_reference[kMaxEquationFields]{};  ///< Explicit compensation magnitude per target.
  int slot_group_offset[kMaxEquationFields]{};  ///< First group index per canonical slot.
  int slot_group_count[kMaxEquationFields]{};   ///< Number of groups per canonical slot.
  mutable std::size_t executed_forwards{0};   ///< Instrumented forward FFT calls.
  mutable std::size_t executed_inverses{0};   ///< Instrumented inverse FFT calls.

  /// Per-solver ABM corrector spectral source cache owned with `StepOpsBase`.
  struct AbmSourceCache {
    bool active{false};         ///< True while inside an ABM corrector loop.
    double time{0.0};           ///< Stage-end time for the active cache.
    bool populated{false};      ///< True after the first corrector pass fills `hat`.
    std::vector<Spectrum> hat;  ///< Cached spectral source fields in solver residency.
  };

  AbmSourceCache abm_source_cache;  ///< RAII source cache freed before Kokkos teardown.

  /**
   * \brief Activate the ABM corrector spectral source cache for stage-end time `t`.
   * \param t Stage-end physical time at which the source is evaluated and cached.
   */
  void beginAbmSourceCache(double t) noexcept {
    abm_source_cache.active = true;
    abm_source_cache.time = t;
    abm_source_cache.populated = false;
  }

  /// \brief Deactivate the ABM corrector spectral source cache scope.
  void endAbmSourceCache() noexcept { abm_source_cache.active = false; }
  Real k2;                                    ///< Local squared wavenumbers, also used for symbols.
  Real kx;                                    ///< Local signed x wavenumbers for spectral derivatives.
  Real ky;                                    ///< Local signed y wavenumbers for spectral derivatives.
  Real kz;                                    ///< Local signed z wavenumbers for spectral derivatives.
  ConstFields state;                          ///< Cached state references used by bulk diagnostic.
  ConstFields band;                           ///< Cached band-limited inputs for density.
  ConstFields grad;                           ///< Cached gradient references (layout a*dim+c).
  ConstFields lap;                            ///< Cached Laplacian references.
  Fields density;                             ///< Cached density output references.

  /// \return Residency of the execution space (Host or Device).
  virtual FieldResidency residency() const noexcept = 0;

  /// \return Bytes of owned spectral metadata, excluding the FFT.
  virtual std::size_t metadataBytes() const = 0;

  /**
   * \brief Initialize a real field to zero in its resident memory space.
   * \param field Destination field.
   */
  static void zero(Real& field);

  /**
   * \brief Initialize a spectral field to zero in its resident memory space.
   * \param field Destination spectrum.
   */
  virtual void zeroSpectrum(Spectrum& field) const = 0;

  /**
   * \brief Verify a live state field may be replaced by a restart candidate.
   * \param field Live state field, with no active host staging lease.
   */
  virtual void checkRestartField(const Real& field) const = 0;

  /**
   * \brief Copy into existing storage and optionally apply the cached mask.
   * \param in Input spectrum; may alias out.
   * \param out Destination spectrum.
   * \param filter Whether to mask the rejected modes.
   */
  virtual void copyFiltered(const Spectrum& in, Spectrum& out, bool filter) const = 0;

  /**
   * \brief Multiply by the real nonlinear symbol.
   * \param target Spectrum to scale.
   * \param p Nonlinear symbol with zero imaginary part.
   */
  virtual void multiply(Spectrum& target, const Spectrum& p) const = 0;

  /**
   * \brief Fused filter + linear-in-`k^2` scale + overwrite/add accumulation.
   * \param src          Source spectrum (read-only).
   * \param dst          Destination spectrum (written or accumulated in place).
   * \param filter       When true, zero rejected 2/3-rule modes.
   * \param const_factor Constant multiplier term.
   * \param k2_factor    Coefficient multiplying \verbatim |k|^2 \endverbatim.
   * \param overwrite    When true, assign `dst`; otherwise add into `dst`.
   */
  virtual void accumulateFilteredScaled(const Spectrum& src, Spectrum& dst,
                                        bool filter, double const_factor,
                                        double k2_factor,
                                        bool overwrite) const = 0;

  /**
   * \brief Write `dst = -k^2 src` over the spectral slab.
   * \param src Input spectrum.
   * \param dst Output spectrum; may alias src.
   */
  virtual void laplacianSymbol(const Spectrum& src, Spectrum& dst) const = 0;

  /**
   * \brief Write `dst = i k_axis src` over the spectral slab.
   * \param axis 0, 1 or 2.
   * \param src Input spectrum.
   * \param dst Output spectrum; may alias src.
   */
  virtual void derivativeSymbol(int axis, const Spectrum& src, Spectrum& dst) const = 0;

  /**
   * \brief Apply `i k_axis` in place; the k=0 coefficient is exactly zero.
   * \param axis 0, 1 or 2.
   * \param buf Spectrum to modify.
   */
  virtual void multiplyIkInplace(int axis, Spectrum& buf) const = 0;

  /**
   * \brief Add a spectrum without filtering it.
   * \param target Spectrum to modify.
   * \param source Spectrum to add.
   */
  virtual void add(Spectrum& target, const Spectrum& source) const = 0;

  /**
   * \brief Copy one spectrum into existing storage; allocates nothing.
   * \param source Input spectrum.
   * \param destination Destination spectrum of the same shape.
   */
  virtual void copySpectrum(const Spectrum& source, Spectrum& destination) const = 0;

  /**
   * \brief One AB/AM weighted update in the execution space.
   *
   * Computes `state = (previous + h * (w[0]*current + sum_i w[i]*history[i-1]))`
   * divided by `1 - h*linear.real`, componentwise. The weights are copied into
   * a fixed-size capturable array and the history views are materialized before
   * launch, so no host vector of Fields crosses into the kernel.
   *
   * \param state Advanced spectrum; may differ from `previous`.
   * \param previous The u^n the corrector re-applies from.
   * \param current The current Nhat (N^n or N^{n+1}).
   * \param linear Linear symbol Lhat.
   * \param history Most-recent-first history; may be null when entries == 1.
   * \param entries Number of weights, 1..5.
   * \param weights Host weights; copied by value into the kernel launch.
   * \param h Stage step.
   */
  virtual void abmCombine(Spectrum& state, const Spectrum& previous,
                           const Spectrum& current, const Spectrum& linear,
                           const Spectrum* history, int entries,
                           const double* weights, double h) const = 0;

  /**
   * \brief Apply the shared stabilized update componentwise.
   * \param state Spectrum to advance.
   * \param density Explicit spectral term.
   * \param linear Linear symbol.
   * \param h Stage step.
   * \param s Stabilization coefficient.
   */
  virtual void update(Spectrum& state, const Spectrum& density, const Spectrum& linear,
                      double h, double s) const = 0;

  /**
   * \brief First implicit-explicit stage of ARS(2,2,2) startup for IMEX-BDF2.
   * \param stage1 Output spectrum receiving the intermediate stage `u^(1)`.
   * \param u0     Start-of-step spectrum `u^n`.
   * \param n0     Explicit nonlinear spectrum `N^n`.
   * \param linear Linear operator symbol `Lhat`.
   * \param h      Step size.
   * \param s      Stabilization coefficient.
   */
  virtual void imexArs222Stage1(Spectrum& stage1, const Spectrum& u0,
                                const Spectrum& n0, const Spectrum& linear,
                                double h, double s) const = 0;

  /**
   * \brief Second stage of ARS(2,2,2) startup with embedded SSI error reduction.
   * \param grid   Resolved grid for Hermitian weights.
   * \param u1_io  On input `u^(1)`; overwritten with `u^{n+1}`.
   * \param u0     Start-of-step spectrum `u^n`.
   * \param n0     Explicit nonlinear spectrum `N^n`.
   * \param n1     Explicit nonlinear spectrum `N^(1)`.
   * \param linear Linear operator symbol `Lhat`.
   * \param h      Step size.
   * \param s      Stabilization coefficient.
   * \return Rank-local spectral error, norm sums, and finiteness status.
   */
  virtual ImexErrorReduction imexArs222Stage2(
      const SpectralGrid& grid, Spectrum& u1_io, const Spectrum& u0,
      const Spectrum& n0, const Spectrum& n1, const Spectrum& linear,
      double h, double s) const = 0;

  /**
   * \brief Variable-step stabilized IMEX-BDF2 update with embedded SSI error reduction.
   *
   * Advances `u_io` in place while shifting the previous state and explicit
   * term (`u_prev_io <- u^n`, `n_prev_io <- N^n`) without extra spectral copies.
   *
   * \param grid      Resolved grid for Hermitian weights.
   * \param u_io      On input `u^n`; overwritten with `u^{n+1}`.
   * \param u_prev_io On input `u^{n-1}`; overwritten with `u^n`.
   * \param n_now     Explicit nonlinear spectrum `N^n`.
   * \param n_prev_io On input `N^{n-1}`; overwritten with `N^n`.
   * \param linear    Linear operator symbol `Lhat`.
   * \param h         Current step size.
   * \param omega     Step-size ratio `h / h_prev`.
   * \param s         Stabilization coefficient.
   * \return Rank-local spectral error, norm sums, and finiteness status.
   */
  virtual ImexErrorReduction imexBdf2Step(
      const SpectralGrid& grid, Spectrum& u_io, Spectrum& u_prev_io,
      const Spectrum& n_now, Spectrum& n_prev_io, const Spectrum& linear,
      double h, double omega, double s) const = 0;

  /**
   * \brief Reduce finite values and check for nonfinite cells.
   * \param field Resident real field.
   * \return Finite partial sum and flag (true when all values are finite).
   */
  virtual std::pair<double, bool> sumFinite(const Real& field) const = 0;

  /**
   * \brief Reduce the unnormalized spectral gradient-energy sum.
   * \param grid Resolved grid for the Hermitian weights.
   * \param field Resident spectrum.
   * \param kappa Energy gradient coefficient.
   * \return Rank-local contribution before Parseval scaling.
   */
  virtual double gradientSum(const SpectralGrid& grid, const Spectrum& field,
                              double kappa) const = 0;

  /**
   * \brief Rebuild the cached spectral filter mask for the selected filter policy.
   * \param grid   Resolved grid with this rank's global origins.
   * \param filter Filter policy (`None`, `TwoThirds`, or `HalfBand`).
   */
  virtual void setFilterMask(const SpectralGrid& grid, SpectralFilter filter) = 0;

  /**
   * \brief Reduce Hermitian-weighted spectral energy and tail bands on one spectrum.
   * \param grid  Resolved grid with this rank's global origins.
   * \param field Resident spectral field matching `k2.shape3()`.
   * \return Rank-local spectral tail reduction sums and finiteness flag.
   */
  virtual SpectralTailReduction spectralTailReduce(
      const SpectralGrid& grid, const Spectrum& field) const = 0;

  /**
   * \brief Zero-pad a serial base spectrum into a 2x-padded spectrum in-place on Exec.
   * \param base_grid Base grid extents.
   * \param pad_grid  Padded grid extents.
   * \param src       Base spectral field (rank-1 full box).
   * \param dst       Padded spectral field (rank-1 full box); overwritten.
   * \param scale     Normalization factor `N_pad / N_base`.
   */
  virtual void prolongSpectrumSerial(const SpectralGrid& base_grid,
                                     const SpectralGrid& pad_grid,
                                     const Spectrum& src, Spectrum& dst,
                                     double scale) const = 0;

  /**
   * \brief Restrict a 2x-padded serial spectrum back to base modes on Exec.
   * \param base_grid Base grid extents.
   * \param pad_grid  Padded grid extents.
   * \param src       Padded spectral field (rank-1 full box).
   * \param dst       Base spectral field (rank-1 full box); overwritten.
   * \param scale     Normalization factor `N_base / N_pad`.
   */
  virtual void restrictSpectrumSerial(const SpectralGrid& base_grid,
                                      const SpectralGrid& pad_grid,
                                      const Spectrum& src, Spectrum& dst,
                                      double scale) const = 0;

  /// \brief Fence the execution space so asynchronous kernels have completed.
  virtual void fence() const = 0;

 protected:
  /**
   * \brief Construct base spectral metadata storage from a prepared FieldFft.
   * \param hooks Device hooks for the selected model (empty on Host).
   * \param kind Requested FFT representation.
   * \param plan Prepared FieldFft.
   * \param residency Residency matching the target execution space.
   */
  StepOpsBase(std::optional<DeviceThermodynamics> hooks, FftKind kind,
              FieldFft&& plan, FieldResidency residency)
      : model(std::move(hooks)),
        fft(std::move(plan)),
        hermitian(kind == FftKind::R2C),
        k2("step_k_squared", fft.spectralShape()[0], fft.spectralShape()[1],
           fft.spectralShape()[2], residency),
        kx("step_kx", k2.extent(0), k2.extent(1), k2.extent(2), residency),
        ky("step_ky", k2.extent(0), k2.extent(1), k2.extent(2), residency),
        kz("step_kz", k2.extent(0), k2.extent(1), k2.extent(2), residency) {}
};

/**
 * \brief Execution-space-parameterized spectral operations and metadata.
 * \tparam Exec Kokkos execution space (`HostExec` or `DeviceExec`).
 */
template <class Exec>
class StepOps : public StepOpsBase {
 public:
  using Mask = Kokkos::View<unsigned char*, typename Exec::memory_space>;  ///< Cached spectral mask.

  /**
   * \brief Adopt a plan and populate its spectral metadata in Exec's space.
   * \param grid Periodic grid with the plan's global origins.
   * \param hooks Generated device hooks for the selected model (empty on Host).
   * \param kind Requested FFT representation.
   * \param plan Prepared FieldFft for Exec.
   */
  StepOps(const SpectralGrid& grid, std::optional<DeviceThermodynamics> hooks,
          FftKind kind, FieldFft&& plan);

  FieldResidency residency() const noexcept override;
  std::size_t metadataBytes() const override;
  void zeroSpectrum(Spectrum& field) const override;
  void checkRestartField(const Real& field) const override;
  void copyFiltered(const Spectrum& in, Spectrum& out, bool filter) const override;
  void multiply(Spectrum& target, const Spectrum& p) const override;
  void accumulateFilteredScaled(const Spectrum& src, Spectrum& dst,
                                bool filter, double const_factor,
                                double k2_factor,
                                bool overwrite) const override;
  void laplacianSymbol(const Spectrum& src, Spectrum& dst) const override;
  void derivativeSymbol(int axis, const Spectrum& src, Spectrum& dst) const override;
  void multiplyIkInplace(int axis, Spectrum& buf) const override;
  void add(Spectrum& target, const Spectrum& source) const override;
  void copySpectrum(const Spectrum& source, Spectrum& destination) const override;
  void abmCombine(Spectrum& state, const Spectrum& previous,
                   const Spectrum& current, const Spectrum& linear,
                   const Spectrum* history, int entries,
                   const double* weights, double h) const override;
  void update(Spectrum& state, const Spectrum& density, const Spectrum& linear,
              double h, double s) const override;
  void imexArs222Stage1(Spectrum& stage1, const Spectrum& u0,
                        const Spectrum& n0, const Spectrum& linear,
                        double h, double s) const override;
  ImexErrorReduction imexArs222Stage2(
      const SpectralGrid& grid, Spectrum& u1_io, const Spectrum& u0,
      const Spectrum& n0, const Spectrum& n1, const Spectrum& linear,
      double h, double s) const override;
  ImexErrorReduction imexBdf2Step(
      const SpectralGrid& grid, Spectrum& u_io, Spectrum& u_prev_io,
      const Spectrum& n_now, Spectrum& n_prev_io, const Spectrum& linear,
      double h, double omega, double s) const override;
  std::pair<double, bool> sumFinite(const Real& field) const override;
  double gradientSum(const SpectralGrid& grid, const Spectrum& field,
                      double kappa) const override;
  void setFilterMask(const SpectralGrid& grid, SpectralFilter filter) override;
  SpectralTailReduction spectralTailReduce(
      const SpectralGrid& grid, const Spectrum& field) const override;
  void prolongSpectrumSerial(const SpectralGrid& base_grid,
                             const SpectralGrid& pad_grid,
                             const Spectrum& src, Spectrum& dst,
                             double scale) const override;
  void restrictSpectrumSerial(const SpectralGrid& base_grid,
                              const SpectralGrid& pad_grid,
                              const Spectrum& src, Spectrum& dst,
                              double scale) const override;
  void fence() const override;

 private:
  Mask mask_;
};

extern template class StepOps<HostExec>;
#ifdef ALOUETTE_HAVE_GPU
extern template class StepOps<DeviceExec>;
/// Compatibility class for the device step helper.
class DeviceStep final : public StepOps<DeviceExec> {
 public:
  using StepOps<DeviceExec>::StepOps;
};
#else
/// Inert implementation type when GPU capability is not compiled.
class DeviceStep {};
#endif

/**
 * \brief Create a StepOps instance for the requested execution kind.
 * \param exec Target execution kind (`Host` or `Device`/`Cuda`).
 * \param grid Periodic grid with the plan's global origins.
 * \param hooks Device hooks for the selected model (empty on Host).
 * \param kind Requested FFT representation.
 * \param plan Prepared FieldFft matching `exec`.
 * \return Owning pointer to the constructed StepOpsBase.
 */
std::unique_ptr<StepOpsBase> makeStepOps(
    ExecutionKind exec, const SpectralGrid& grid,
    std::optional<DeviceThermodynamics> hooks, FftKind kind, FieldFft&& plan);

}  // namespace alouette::detail

namespace alouette {
class StabilizedSemiImplicit;
}  // namespace alouette

namespace alouette::detail {

/// Instrumented FFT execution counts recorded on one solver instance.
struct ExecutedTransformCounts {
  std::size_t forwards{0};  ///< Executed forward FFT calls.
  std::size_t inverses{0};  ///< Executed inverse FFT calls.

  /// \return Total executed FFT calls (`forwards + inverses`).
  std::size_t total() const noexcept { return forwards + inverses; }
};

/**
 * \brief Read instrumented FFT execution counters from a solver.
 * \param solver Solver instance to inspect.
 * \return Accumulated forward and inverse transform counts.
 */
ExecutedTransformCounts executedTransformCounts(
    const StabilizedSemiImplicit& solver) noexcept;

/**
 * \brief Reset instrumented FFT execution counters on a solver to zero.
 * \param solver Solver instance to reset.
 */
void resetExecutedTransformCounts(
    const StabilizedSemiImplicit& solver) noexcept;

}  // namespace alouette::detail
