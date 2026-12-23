// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file StabilizedSemiImplicit.cxx
 * \brief StabilizedSemiImplicit: the default integrator and the base class for
 *        the others.
 * \author Tommaso Barani
 */
#include "alouette/time/StabilizedSemiImplicit.h"
#include "DeviceStep.h"
#include "StabilizedMath.h"

#include "alouette/core/Runtime.h"
#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "alouette/io/Checkpoint.h"
#include "alouette/io/RunManifest.h"
#include "alouette/models/PhysicsIdentity.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace alouette {
namespace detail {
namespace {

struct AbmSourceCacheEntry {
  double time = 0.0;
  bool populated = false;
  std::vector<Field<std::complex<double>>> hat;
};

struct AbmSourceCacheState {
  std::mutex mutex;
  std::unordered_map<const StabilizedSemiImplicit*, AbmSourceCacheEntry> entries;
};

AbmSourceCacheState& abm_source_cache_state() {
  static AbmSourceCacheState state;
  return state;
}

thread_local const StabilizedSemiImplicit* tls_source_cache_solver = nullptr;
thread_local double tls_source_cache_time = 0.0;

}  // namespace

/**
 * \brief Activate per-solver ABM corrector source caching for stage-end time `t`.
 * \param solver Solver instance entering its corrector loop.
 * \param t Stage-end physical time at which the source is cached.
 */
void begin_abm_source_cache(const StabilizedSemiImplicit* solver, double t) {
  auto& state = abm_source_cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  auto& entry = state.entries[solver];
  entry.time = t;
  entry.populated = false;
  tls_source_cache_solver = solver;
  tls_source_cache_time = t;
}

/// \brief Deactivate the thread-local ABM corrector source cache scope.
void end_abm_source_cache() noexcept {
  tls_source_cache_solver = nullptr;
}

/**
 * \brief Release any ABM source cache owned by `solver` on destruction.
 * \param solver Solver instance being destroyed.
 */
void erase_abm_source_cache(const StabilizedSemiImplicit* solver) noexcept {
  auto& state = abm_source_cache_state();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.entries.erase(solver);
}

}  // namespace detail

namespace {

void validate_step_args(void* mpi_comm, bool distributed_cuda,
                        const detail::StepOpsBase& step_ops,
                        const std::vector<Field<double>>& u, double h,
                        double t) {
  auto check = [&] {
    if (!(h > 0.0) || !std::isfinite(h)) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::advance: h must be positive and finite");
    }
    if (!std::isfinite(t)) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::advance: t must be finite");
    }
    for (const auto& f : u) step_ops.check_restart_field(f);
  };
  if (distributed_cuda) {
    core::collective_guard(mpi_comm, "CUDA step preflight", check);
  } else {
    check();
  }
}

}  // namespace

StabilizedSemiImplicit::StabilizedSemiImplicit(const SpectralGrid& grid,
                                               const Model& model, double dt,
                                               void* mpi_comm, FftKind kind)
    : StabilizedSemiImplicit(grid, model, dt, mpi_comm, kind, ExecutionKind::Host) {}

StabilizedSemiImplicit::StabilizedSemiImplicit(const SpectralGrid& grid,
                                               const Model& model, double dt,
                                               void* mpi_comm, FftKind kind,
                                               ExecutionKind exec, CudaTransport transport)
    : grid_(grid), model_(&model), dt_(dt), cuda_transport_(transport) {
  // Resolve the communicator ONCE. nullptr is the documented default and means
  // "today's world behaviour", so every existing caller is byte-identical: the
  // same Runtime::mpi_comm() value is used, at the same points, as before this
  // parameter existed. A serial micro handle passes MPI_COMM_SELF instead
  // (docs/DESIGN_SLOTH_COUPLING.md 2.2, 3.9), and every collective below --
  // the FFT backend, lyapunov()'s reductions and both checkpoint paths --
  // follows this member rather than re-reading the world communicator.
  mpi_comm_ = (mpi_comm != nullptr) ? mpi_comm : Runtime::mpi_comm();
  // Check execution before branching into mutually incompatible plan collectives.
  // Sanctioned opaque MPI boundary.
  const auto comm = core::to_mpi_comm(mpi_comm_);
  int ranks = 1;
  if (cuda_execution_compiled()) {
    MPI_Comm_size(comm, &ranks);
    if (ranks > 1) {
      const std::array local{static_cast<int>(exec), static_cast<int>(transport)};
      auto root = local;
      MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0, comm);
      core::collective_guard(mpi_comm_, "solver execution agreement", [&] {
        if (local != root) throw std::invalid_argument("ranks disagree on execution or transport");
      });
      distributed_cuda_ = exec == ExecutionKind::Cuda;
    }
  }
  if (exec == ExecutionKind::Host && transport != CudaTransport::Staged)
    throw std::invalid_argument("CUDA transport requires CUDA execution");
  int nf = 0;
  bool any_grad = false;
  bool any_lap = false;
  bool any_flux = false;
  cuda_guard("solver model preflight", [&] {
  // `dt <= 0` alone accepts +inf, and `!(dt > 0)` alone accepts NaN (all NaN
  // comparisons are false); either degenerates every update silently, so
  // finiteness is checked explicitly (audit "Additional concerns" 1).
  if (!(dt_ > 0.0) || !std::isfinite(dt_)) {
    throw std::invalid_argument(
        "StabilizedSemiImplicit: dt must be positive and finite");
  }
  nf = model.n_fields();
  if (nf <= 0) {
    throw std::invalid_argument("StabilizedSemiImplicit: model has no fields");
  }

  caps_.clear();
  caps_.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    const FieldCapabilities cap = model.field_capabilities(a);
    caps_.push_back(cap);
    any_grad = any_grad || cap.needs_gradient;
    any_lap = any_lap || cap.needs_laplacian;
    any_flux = any_flux || cap.has_flux;
  }
  need_derivs_ = model.needs_gradients() || any_grad || any_lap;

  // D2 (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md): the flux is built from the
  // derivative view, so `has_flux(a)` when neither `needs_gradients()` nor any
  // field's `needs_gradient` is set would assemble the flux from absent
  // derivatives. Refuse the combination HERE, loudly, rather than throwing
  // mid-stage or -- worse -- treating whatever the derivative views hold as
  // physics.
  if (!model.needs_gradients() && !any_grad) {
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].has_flux) {
        throw std::invalid_argument(
            "StabilizedSemiImplicit: field " + std::to_string(a) +
            " declares has_flux() but the model does not declare "
            "needs_gradients(); the flux needs at least the first derivatives");
      }
    }
  }
  });

  if (exec != ExecutionKind::Host && exec != ExecutionKind::Cuda) {
    throw std::invalid_argument("StabilizedSemiImplicit: unknown execution kind");
  }
  if (exec == ExecutionKind::Cuda && !cuda_execution_compiled()) {
    throw std::invalid_argument("StabilizedSemiImplicit: CUDA requires ALOUETTE_WITH_GPU=ON");
  }

  // The FFT plan owns the pencil decomposition. Its LOCAL box is the only
  // authority on how much data this rank holds; the grid is told where that
  // box sits in the global index space so that wavenumbers and dealiasing use
  // GLOBAL modes (a rank holding local j owns global mode oy0 + j). The
  // communicator is the solver's own: on the default path it is exactly
  // Runtime::mpi_comm(), so the decomposition is unchanged; a micro handle
  // passes MPI_COMM_SELF and the cell decomposes over itself (one rank).
  //
  // The kind is the caller's choice (docs/DESIGN_R2C.md D7/A5) and selects
  // the transform, not the physics: for r2c the SPECTRAL box is halved along x
  // (Nx/2+1 stored modes), so the two extents are read separately below.
  std::optional<detail::DeviceThermodynamics> hooks;
#ifdef ALOUETTE_HAVE_GPU
  if (exec == ExecutionKind::Cuda) {
    std::string physics;
    cuda_guard("CUDA model preflight", [&] {
      // Hand-written families first: their factory is the one that can carry a
      // runtime parameter pack. The generated registry is the loud fallback.
      hooks = detail::device_handwritten(model);
      if (!hooks) hooks = detail::device_thermodynamics(model);
      if (need_derivs_ ? hooks->density3 == nullptr : hooks->density == nullptr)
        throw std::invalid_argument("CUDA thermodynamics: missing required density hook");
      for (int a = 0; a < model.n_fields(); ++a)
        if (caps_[static_cast<std::size_t>(a)].has_flux && hooks->flux == nullptr)
          throw std::invalid_argument("CUDA thermodynamics: missing required flux hook");
      if (model.has_source() && hooks->source == nullptr)
        throw std::invalid_argument("CUDA thermodynamics: missing required source hook");
      if (distributed_cuda_) physics = canonical_physics_definition(model.physics_definition());
    });
    if (distributed_cuda_) {
      const std::array local{grid_.Lx, grid_.Ly, grid_.Lz, dt_};
      auto reference = local;
      MPI_Bcast(reference.data(), static_cast<int>(reference.size()), MPI_DOUBLE, 0, comm);
      int length = 0;
      cuda_guard("CUDA model agreement", [&] {
        if (physics.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
          throw std::invalid_argument("physics definition exceeds MPI count limit");
        length = static_cast<int>(physics.size());
        if (local != reference) throw std::invalid_argument("ranks disagree on grid lengths or dt");
      });
      MPI_Bcast(&length, 1, MPI_INT, 0, comm);
      auto root = std::string{};
      cuda_guard("CUDA model agreement buffer", [&] {
        root = physics;
        root.resize(static_cast<std::size_t>(length));
      });
      MPI_Bcast(root.data(), length, MPI_CHAR, 0, comm);
      cuda_guard("CUDA model agreement", [&] {
        if (physics != root) throw std::invalid_argument("physics differs between ranks");
      });
    }
  }
#endif

  FieldFft plan(kind, {grid_.Nx, grid_.Ny, grid_.Nz}, mpi_comm_, exec, transport);
  const auto real_shape = plan.real_shape();
  const auto spectral_shape = plan.spectral_shape();
  const auto out_low = plan.origin();
  // Under r2c the outbox and inbox origins coincide (checked by the plan).
  grid_.ox0 = out_low[0];
  grid_.oy0 = out_low[1];
  grid_.oz0 = out_low[2];
  cuda_guard("CUDA spectral metadata allocation", [&] {
    step_ops_ = detail::make_step_ops(exec, grid_, std::move(hooks), kind, std::move(plan));
  });
  const FieldResidency residency = step_ops_->residency();
  const auto [nx, ny, nz] = real_shape;
  const auto [snx, sny, snz] = spectral_shape;

  cuda_guard("CUDA solver buffers", [&] {
  u_.reserve(static_cast<std::size_t>(nf));
  ubl_.reserve(static_cast<std::size_t>(nf));
  nloc_.reserve(static_cast<std::size_t>(nf));
  src_.reserve(static_cast<std::size_t>(nf));
  uhat_.reserve(static_cast<std::size_t>(nf));
  nhat_.reserve(static_cast<std::size_t>(nf));
  Lhat_.reserve(static_cast<std::size_t>(nf));
  Phat_.reserve(static_cast<std::size_t>(nf));

  for (int a = 0; a < nf; ++a) {
    const std::string tag = std::to_string(a);
    // The real buffers are the LOCAL pencil slab, not the global grid; the
    // spectral buffers are the OUTBOX slab (halved along x under r2c).
    u_.emplace_back("u_" + tag, nx, ny, nz, residency);
    ubl_.emplace_back("ubl_" + tag, nx, ny, nz, residency);
    nloc_.emplace_back("nloc_" + tag, nx, ny, nz, residency);
    src_.emplace_back("src_" + tag, nx, ny, nz, residency);
    uhat_.emplace_back("uhat_" + tag, snx, sny, snz, residency);
    nhat_.emplace_back("nhat_" + tag, snx, sny, snz, residency);
    Lhat_.emplace_back("Lhat_" + tag, snx, sny, snz, residency);
    Phat_.emplace_back("Phat_" + tag, snx, sny, snz, residency);
    S_.push_back(model.stabilization(a));
  }

  work_hat_ =
      std::make_unique<Spectrum>("work_hat", snx, sny, snz, residency);
  in_cplx_ =
      std::make_unique<Spectrum>("in_cplx", snx, sny, snz, residency);
  step_ops_->zero_spectrum(*work_hat_);
  step_ops_->zero_spectrum(*in_cplx_);

  derivs_.n_fields = nf;
  derivs_.dim = (grid_.Nz > 1) ? 3 : 2;
  // Derivatives, allocated ONLY for fields that requested them via
  // field_capabilities(): non-requesting fields get 0x0x0 placeholders to
  // preserve flat `a * dim + c` indexing while saving 100% of slab bytes.
  // 2D is Nz == 1, and the z-derivative of anything is then identically zero.
  // The GLOBAL Nz decides, NOT this rank's slab depth: `nz` is the plan's
  // local box, so a decomposition that leaves ONE z-plane per rank would
  // otherwise allocate only x/y gradients while the spectral Laplacian kept the
  // z wavenumbers -- every z chain-rule term of a derivative-taking model
  // silently dropped (audit F01, pinned by thermal.phase_field_3d).
  if (need_derivs_) {
    grad_.reserve(static_cast<std::size_t>(nf) * derivs_.dim);
    lap_.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      const FieldCapabilities& cap = caps_[static_cast<std::size_t>(a)];
      for (int c = 0; c < derivs_.dim; ++c) {
        grad_.emplace_back("grad_" + std::to_string(a) + "_" +
                               std::to_string(c),
                           cap.needs_gradient ? nx : 0,
                           cap.needs_gradient ? ny : 0,
                           cap.needs_gradient ? nz : 0, residency);
      }
      lap_.emplace_back("lap_" + std::to_string(a),
                        cap.needs_laplacian ? nx : 0,
                        cap.needs_laplacian ? ny : 0,
                        cap.needs_laplacian ? nz : 0, residency);
    }
    // Views are taken AFTER the last emplace_back, so no reallocation can
    // invalidate them.
    for (const Field<double>& g : grad_) {
      derivs_.grad.push_back(std::cref(g));
    }
    for (const Field<double>& l : lap_) {
      derivs_.lap.push_back(std::cref(l));
    }
    for (Field<double>& g : grad_) {
      if (g.size() > 0) detail::StepOpsBase::zero(g);
    }
    for (Field<double>& l : lap_) {
      if (l.size() > 0) detail::StepOpsBase::zero(l);
    }
  }

  // Flux buffers (F02), allocated ONLY when some field opts in via
  // field_capabilities().has_flux: the layout is the FULL n_fields * dim,
  // indexed a * dim + c (D3's buffer contract -- uniform indexing), with 0-size
  // (0, 0, 0) placeholder slabs for non-opting fields so only opting fields
  // allocate dim * real_bytes. A model without the hook allocates nothing and
  // runs no extra transform or arithmetic, so its path stays byte-identical.
  // The active buffers are zeroed here; the model fills only the slabs of the
  // fields it declared.
  if (any_flux) {
    flux_.reserve(static_cast<std::size_t>(nf) * derivs_.dim);
    for (int b = 0; b < nf; ++b) {
      const bool active = caps_[static_cast<std::size_t>(b)].has_flux;
      for (int c = 0; c < derivs_.dim; ++c) {
        flux_.emplace_back(
            "flux_" + std::to_string(b) + "_" + std::to_string(c),
            active ? nx : 0, active ? ny : 0, active ? nz : 0, residency);
      }
    }
    for (Field<double>& f : flux_) {
      if (f.size() > 0) detail::StepOpsBase::zero(f);
    }
  }

  step_ops_->band = ubl_view();
  step_ops_->density = nloc_view();
  step_ops_->grad = derivs_.grad;
  step_ops_->lap = derivs_.lap;
  for (int a = 0; a < nf; ++a) {
    detail::StepOpsBase::zero(u_[a]);
    detail::StepOpsBase::zero(ubl_[a]);
    detail::StepOpsBase::zero(nloc_[a]);
    detail::StepOpsBase::zero(src_[a]);
    step_ops_->zero_spectrum(uhat_[a]);
    step_ops_->zero_spectrum(nhat_[a]);
    step_ops_->zero_spectrum(Lhat_[a]);
    step_ops_->zero_spectrum(Phat_[a]);
    step_ops_->state.emplace_back(std::cref(u_[a]));
    if (step_ops_->model.has_value()) {
      step_ops_->model->symbols(step_ops_->model->parameters.get(), a,
                                step_ops_->k2, Lhat_[a], Phat_[a]);
    } else {
      model_->linear_symbol(a, grid_, Lhat_[a]);
      model_->nonlinear_symbol(a, grid_, Phat_[a]);
    }
  }
  });
}

StabilizedSemiImplicit::~StabilizedSemiImplicit() {
  detail::erase_abm_source_cache(this);
}

SolverWorkload StabilizedSemiImplicit::workload_report() const {
  SolverWorkload report;
  const CheckpointIntegration integration = integration_metadata();
  report.scheme = integration.scheme;
  report.corrector_steps = integration.corrector_steps;
  report.substeps = (substeps_ > 0) ? substeps_ : 1;
  report.n_fields = n_fields();
  report.derivative_dim = derivs_.dim;
  report.needs_gradients = need_derivs_;
  std::size_t evolving_fields = 0;
  std::size_t active_flux_fields = 0;
  std::size_t deriv_inverses = 0;
  for (int a = 0; a < report.n_fields; ++a) {
    const FieldCapabilities& cap = caps_[static_cast<std::size_t>(a)];
    if (cap.has_flux) {
      ++report.flux_fields;
    }
    if (cap.needs_gradient) {
      deriv_inverses += static_cast<std::size_t>(derivs_.dim);
    }
    if (cap.needs_laplacian) {
      ++deriv_inverses;
    }
    if (!cap.frozen) {
      ++evolving_fields;
      if (cap.has_flux) {
        ++active_flux_fields;
      }
    }
  }
  report.global_cells = static_cast<std::size_t>(grid_.Nx) *
                        static_cast<std::size_t>(grid_.Ny) *
                        static_cast<std::size_t>(grid_.Nz);
  // The constructor guarantees at least one field, and every field has the
  // same extents; reading the first one is the actual allocation, not a
  // re-derivation from the grid.
  report.local_real_cells = u_.front().size();
  report.local_spectral_modes = uhat_.front().size();
  const std::size_t real_bytes =
      report.local_real_cells * sizeof(double);
  const std::size_t spectral_bytes =
      report.local_spectral_modes * sizeof(std::complex<double>);
  const std::size_t nf = static_cast<std::size_t>(report.n_fields);
  report.state_payload_bytes = nf * real_bytes;
  report.state_real_bytes = 4 * nf * real_bytes;
  report.state_spectral_bytes = 4 * nf * spectral_bytes;
  report.shared_spectral_bytes = (1 + static_cast<int>(in_cplx_ != nullptr)) * spectral_bytes;
  if (cuda_execution()) {
    report.shared_spectral_bytes += step_ops_->metadata_bytes();
    report.execution = "cuda";
    report.cuda_fft_workspace_bytes = step_ops_->fft.workspace_bytes();
    report.cuda_restart_host_staging_bytes = 2 * report.state_payload_bytes;
    report.cuda_restart_candidate_bytes = report.state_payload_bytes;
  }
  report.derivative_bytes = 0;
  for (const Field<double>& g : grad_) {
    report.derivative_bytes += g.size() * sizeof(double);
  }
  for (const Field<double>& l : lap_) {
    report.derivative_bytes += l.size() * sizeof(double);
  }
  report.flux_bytes = 0;
  for (const Field<double>& f : flux_) {
    report.flux_bytes += f.size() * sizeof(double);
  }
  report.scheme_history_bytes = scheme_history_bytes();

  // One advance(): state forward, band-limited inverse, nonlinear forward,
  // state inverse, plus the derivative and flux transforms the model asked
  // for. A corrector iteration repeats the whole advance, so the per-step
  // total multiplies by (1 + corrector_steps); step() multiplies by substeps.
  report.state_forward = nf;
  report.band_limit_inverse = nf;
  report.nonlinear_forward = evolving_fields;
  report.state_inverse = evolving_fields;
  report.derivative_inverse = deriv_inverses;
  report.flux_forward = active_flux_fields *
                        static_cast<std::size_t>(derivs_.dim);
  report.source_forward = model_->has_source() ? evolving_fields : 0;
  return report;
}

ConstFields StabilizedSemiImplicit::ubl_view() const {
  ConstFields v;
  v.reserve(ubl_.size());
  for (const auto& f : ubl_) {
    v.emplace_back(std::cref(f));
  }
  return v;
}

Fields StabilizedSemiImplicit::nloc_view() {
  Fields v;
  v.reserve(nloc_.size());
  for (auto& f : nloc_) {
    v.emplace_back(std::ref(f));
  }
  return v;
}

Fields StabilizedSemiImplicit::flux_view() {
  Fields v;
  v.reserve(flux_.size());
  for (auto& f : flux_) {
    v.emplace_back(std::ref(f));
  }
  return v;
}

void StabilizedSemiImplicit::apply_dealias(
    Field<std::complex<double>>& f) const {
  if (!dealias_) {
    return;
  }
  step_ops_->copy_filtered(f, f, true);
}

void StabilizedSemiImplicit::step() {
  const int nsub = (substeps_ > 0) ? substeps_ : 1;
  const double h = dt_ / static_cast<double>(nsub);
  if (nsub > 1) {
    // Hoist state FFTs out of the substep loop on R2C so intermediate substeps
    // evolve uhat_ directly without round-tripping through u_. Keep C2C
    // unhoisted so byte-stable MONO-1 schedules (FftKind::C2C under
    // ALOUETTE_MONOTONE_STRICT=1) preserve exact FNV1a roundoff, while still
    // hoisting step-argument validation out of the substep loop.
    validate_step_args(mpi_comm_, distributed_cuda_, *step_ops_, u_, h,
                       time_ + static_cast<double>(nsub - 1) * h);
    if (fft_kind() == FftKind::R2C) {
      forward_state();
      for (int s = 0; s < nsub; ++s) {
        const double t = time_ + static_cast<double>(s) * h;
        compute_nhat(t);
        apply_update(h, t);
      }
      inverse_state();
    } else {
      for (int s = 0; s < nsub; ++s) {
        const double t = time_ + static_cast<double>(s) * h;
        forward_state();
        compute_nhat(t);
        apply_update(h, t);
        inverse_state();
      }
    }
    if (cuda_execution()) step_ops_->fence();
    time_ += dt_;
    return;
  }
  advance(h, time_);
  time_ += dt_;
}

void StabilizedSemiImplicit::advance(double h, double t) {
  // A06 (the 2026-11-09 audit): the same predicate as the constructor and
  // set_dt. `h <= 0` alone accepts +inf, and `!(h > 0)` alone accepts NaN
  // (all NaN comparisons are false). `h` scales every update and `t` feeds
  // the manufactured source, so one bad call silently corrupts every field.
  // The clock is NOT touched here: advance is the low-level stage primitive,
  // step() is the clock-advancing one.
  validate_step_args(mpi_comm_, distributed_cuda_, *step_ops_, u_, h, t);
  forward_state();
  compute_nhat(t);
  // t is the stage START. apply_update also receives it so a corrector can
  // evaluate time-dependent terms at the stage END t + h, which the outer
  // clock time_ cannot give during substeps (audit F06).
  apply_update(h, t);
  inverse_state();
  if (cuda_execution()) step_ops_->fence();
}

void StabilizedSemiImplicit::forward_state() {
  const int nf = n_fields();
  for (int a = 0; a < nf; ++a) {
    // The LIVE state goes in directly: FieldFft::forward_unchecked is read-only
    // on its real input (stages into scratch for r2c and embeds for c2c).
    forward(u_[a], uhat_[a]);
  }
}

void StabilizedSemiImplicit::forward(const Field<double>& in, Spectrum& out) const {
  step_ops_->fft.forward_unchecked(in, out);
}

void StabilizedSemiImplicit::inverse(const Spectrum& in, Field<double>& out) const {
  step_ops_->fft.inverse_unchecked(in, out);
}

void StabilizedSemiImplicit::compute_derivs(
    int a, const Field<std::complex<double>>& src_hat) {
  const FieldCapabilities& cap = caps_[static_cast<std::size_t>(a)];
  if (cap.needs_laplacian) {
    step_ops_->laplacian_symbol(src_hat, *in_cplx_);
    inverse(*in_cplx_, lap_[static_cast<std::size_t>(a)]);
  }
  if (cap.needs_gradient) {
    for (int c = 0; c < derivs_.dim; ++c) {
      step_ops_->derivative_symbol(c, src_hat, *in_cplx_);
      inverse(*in_cplx_, grad_[static_cast<std::size_t>(a) * derivs_.dim + c]);
    }
  }
}

void StabilizedSemiImplicit::compute_nhat(double t) {
  const int nf = n_fields();
  // Every buffer touched in this function is spectral except the inverse
  // targets (ubl_, nloc_ are written by the plan / the model): the copy
  // from uhat_, the dealiasing, the P_a multiply, the flux accumulation and
  // the source all run over the OUTBOX extents (docs/DESIGN_R2C.md A2).
  const int nx = snx();
  const int ny = sny();
  const int nz = snz();

  // Band-limited copies used to evaluate the nonlinear term.
  for (int a = 0; a < nf; ++a) {
    step_ops_->copy_filtered(uhat_[a], *work_hat_, dealias_);
    inverse(*work_hat_, ubl_[a]);

    // Derivatives of the SAME band-limited field the model is shown, taken from
    // the already-dealiased spectrum in work_hat_ (read-only here). Computing
    // them from ubl_ instead would reintroduce the aliasing that the filter
    // just removed.
    if (need_derivs_) {
      compute_derivs(a, *work_hat_);
    }
  }

  // Local nonlinear densities n_a(u). The derivative-taking overload is used
  // only when the model asked for it; its base implementation forwards to the
  // two-argument one, so both paths are the same code for every existing model.
  if (step_ops_->model.has_value()) {
    const auto& dev_model = *step_ops_->model;
    auto eval_density = [&] {
      if (need_derivs_) {
        dev_model.density3(dev_model.parameters.get(), step_ops_->band, derivs_.grad,
                           derivs_.lap, step_ops_->density);
      } else {
        dev_model.density(dev_model.parameters.get(), step_ops_->band, step_ops_->density);
      }
    };
    if (dev_model.can_fail_locally) {
      cuda_guard("CUDA nonlinear density", eval_density);
    } else {
      eval_density();
    }
  } else if (need_derivs_) {
    model_->explicit_rhs(ubl_view(), derivs_, nloc_view());
  } else {
    model_->explicit_rhs(ubl_view(), nloc_view());
  }

  // Spectral explicit term Nhat_a = P_a . FFT(n_a).
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    forward(nloc_[a], nhat_[a]);
    apply_dealias(nhat_[a]);
    step_ops_->multiply(nhat_[a], Phat_[a]);
  }

  // Flux-divergence terms (audit F02, D3). Added AFTER the P_a multiply above
  // and NOT subject to P_a: the transport is one divergence of a pointwise
  // flux, not a density. The k = 0 coefficient of sum_c i k_c FT(J_c) vanishes
  // identically, so a field with has_flux() cannot change its total on ANY
  // grid, whatever the aliasing in the flux samples -- the structural
  // conservation the expanded pointwise form `a lap v + grad a . grad v`
  // cannot have. Evaluated from the same band-limited fields the density saw
  // (ubl_view), and a model with no opting field never reaches this block
  // (flux_ is empty: no buffers, no transforms, byte-identical path).
  bool any_active_flux = false;
  if (!flux_.empty()) {
    for (int a = 0; a < nf; ++a) {
      const FieldCapabilities& cap = caps_[static_cast<std::size_t>(a)];
      if (!cap.frozen && cap.has_flux) {
        any_active_flux = true;
        break;
      }
    }
  }
  if (any_active_flux) {
    Fields J = flux_view();
    if (step_ops_->model.has_value()) {
      const auto& dev_model = *step_ops_->model;
      auto eval_flux = [&] {
        if (dev_model.flux == nullptr) {
          throw std::logic_error("CUDA model declares has_flux but has no device flux hook");
        }
        dev_model.flux(dev_model.parameters.get(), step_ops_->band, derivs_.grad, J);
      };
      if (dev_model.can_fail_locally) {
        cuda_guard("CUDA flux density", eval_flux);
      } else {
        eval_flux();
      }
    } else {
      model_->flux_density(ubl_view(), derivs_, J);
    }
    for (int a = 0; a < nf; ++a) {
      const FieldCapabilities& cap = caps_[static_cast<std::size_t>(a)];
      if (cap.frozen || !cap.has_flux) {
        continue;
      }
      for (int c = 0; c < derivs_.dim; ++c) {
        const Field<double>& jc =
            flux_[static_cast<std::size_t>(a) * derivs_.dim + c];
        forward(jc, *work_hat_);
        // Per-component dealias BEFORE the i k_c multiply (D3); the k=0
        // coefficient of i*k_c is exactly zero, so the assembled divergence
        // conserves structurally on any grid (audit F02).
        step_ops_->copy_filtered(*work_hat_, *work_hat_, dealias_);
        step_ops_->multiply_ik_inplace(c, *work_hat_);
        step_ops_->add(nhat_[a], *work_hat_);
      }
    }
  }

  if (model_->has_source()) {
    detail::AbmSourceCacheEntry* cache_entry = nullptr;
    if (detail::tls_source_cache_solver == this &&
        detail::tls_source_cache_time == t) {
      auto& state = detail::abm_source_cache_state();
      std::lock_guard<std::mutex> lock(state.mutex);
      auto it = state.entries.find(this);
      if (it != state.entries.end()) {
        cache_entry = &it->second;
      }
    }
    const bool use_cached = cache_entry != nullptr && cache_entry->populated;
    if (use_cached) {
      for (int a = 0; a < nf; ++a) {
        if (caps_[static_cast<std::size_t>(a)].frozen) {
          continue;
        }
        step_ops_->add(nhat_[a], cache_entry->hat[static_cast<std::size_t>(a)]);
      }
      return;
    }

    if (cache_entry != nullptr && cache_entry->hat.empty()) {
      const auto residency = uhat_[0].residency();
      cache_entry->hat.reserve(static_cast<std::size_t>(nf));
      for (int a = 0; a < nf; ++a) {
        const bool frozen = caps_[static_cast<std::size_t>(a)].frozen;
        cache_entry->hat.emplace_back("abm_src_hat_" + std::to_string(a),
                                      frozen ? 0 : nx, frozen ? 0 : ny,
                                      frozen ? 0 : nz, residency);
      }
    }

    if (step_ops_->model.has_value()) {
      const auto& dev_model = *step_ops_->model;
      auto eval_sources = [&] {
        for (int a = 0; a < nf; ++a) {
          if (caps_[static_cast<std::size_t>(a)].frozen) {
            continue;
          }
          dev_model.source(dev_model.parameters.get(), a, grid_, t, src_[a]);
        }
      };
      if (dev_model.can_fail_locally) {
        cuda_guard("CUDA source", eval_sources);
      } else {
        eval_sources();
      }
    } else {
      for (int a = 0; a < nf; ++a) {
        if (caps_[static_cast<std::size_t>(a)].frozen) {
          continue;
        }
        model_->source(a, grid_, t, src_[a]);
      }
    }
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      forward(src_[a], *work_hat_);
      if (cache_entry != nullptr) {
        step_ops_->copy_spectrum(*work_hat_, cache_entry->hat[static_cast<std::size_t>(a)]);
      }
      step_ops_->add(nhat_[a], *work_hat_);
    }
    if (cache_entry != nullptr) {
      cache_entry->populated = true;
    }
  }
}

void StabilizedSemiImplicit::inverse_state() {
  const int nf = n_fields();
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    inverse(uhat_[a], u_[a]);
  }
}

detail::StepOpsBase* StabilizedSemiImplicit::step_ops() noexcept {
  return step_ops_.get();
}

const detail::StepOpsBase* StabilizedSemiImplicit::step_ops() const noexcept {
  return step_ops_.get();
}

detail::DeviceStep* StabilizedSemiImplicit::cuda_step() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return dynamic_cast<detail::DeviceStep*>(step_ops_.get());
#else
  return nullptr;
#endif
}

bool StabilizedSemiImplicit::cuda_execution() const noexcept {
  return step_ops_ != nullptr && step_ops_->residency() == FieldResidency::Device;
}

void StabilizedSemiImplicit::apply_update(double h, double) {
  // The stage time is unused by the base rule: the manufactured source was
  // already folded into nhat_ by compute_nhat(t). It is in the signature for
  // subclasses whose corrector evaluates the source at the stage END t + h
  // (audit F06). Named parameters live in the header.
  const int nf = n_fields();
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    step_ops_->update(uhat_[a], nhat_[a], Lhat_[a], h, S_[a]);
  }
}

void StabilizedSemiImplicit::ensure_lyapunov_scratch() const {
  // The bulk density is REAL (inbox extents); the transform buffer is
  // SPECTRAL (outbox extents -- halved along x under r2c).
  const int nx = lnx();
  const int ny = lny();
  const int nz = lnz();
  const int snx = this->snx();
  const int sny = this->sny();
  const int snz = this->snz();
  const auto residency = u_.front().residency();
  if (!lyap_bulk_) {
    lyap_bulk_ = std::make_unique<Field<double>>("lyap_bulk", nx, ny, nz, residency);
  }
  if (!lyap_hat_) {
    lyap_hat_ =
        std::make_unique<Spectrum>("lyap_hat", snx, sny, snz, residency);
  }
}

double StabilizedSemiImplicit::lyapunov() const {
  // F = int [ f(u) + sum_a (kappa_a/2)|grad u_a|^2 ] dV.
  //
  // The bulk term is local; the gradient term is evaluated SPECTRALLY, which is
  // exact for the discrete field. With the unnormalised forward transform used
  // by the backend (u_j = (1/N) sum_k uhat_k e^{+i k x_j}) Parseval gives
  //
  //   sum_j |grad u_j|^2 = (1/N) sum_k k^2 |uhat_k|^2 ,
  //
  // hence  int |grad u|^2 dV = dV * sum_j |grad u_j|^2
  //                          = (dV/N) sum_k k^2 |uhat_k|^2 .
  //
  // The previous finite-difference stencil was O(dx^2) and carried a
  // wrap-around seam; this has neither, and it needs no global gather.
  //
  // Everything is a GLOBAL reduction over the local slabs, so the value does
  // not depend on the decomposition (AGENTS.md rule 8). The communicator is
  // the solver's: the default path resolves to exactly Runtime::mpi_comm(),
  // while a serial micro handle (MPI_COMM_SELF) reduces over itself and never
  // touches the macro communicator.
  if (!lyap_bulk_ || !lyap_hat_) {
    cuda_guard("CUDA Lyapunov buffers", [&] { ensure_lyapunov_scratch(); });
  }

  // Reinterpreting because this is the documented void* <-> MPI_Comm boundary
  MPI_Comm comm = core::to_mpi_comm(mpi_comm_);
  double local_bulk = 0.0;
  double local_grad = 0.0;
  if (step_ops_->model.has_value()) {
    const auto& dev_model = *step_ops_->model;
    cuda_guard("CUDA Lyapunov bulk", [&] {
      dev_model.bulk(dev_model.parameters.get(), step_ops_->state, *lyap_bulk_);
      const auto [bulk, finite] = step_ops_->sum_finite(*lyap_bulk_);
      local_bulk = finite ? bulk : std::numeric_limits<double>::quiet_NaN();
    });
    for (int a = 0; a < n_fields(); ++a) {
      const auto kappa = dev_model.kappa[a];
      if (kappa == 0.0) continue;
      forward(u_[a], *lyap_hat_);
      local_grad += step_ops_->gradient_sum(grid_, *lyap_hat_, kappa);
    }
  } else {
    model_->bulk_density(step_ops_->state, *lyap_bulk_);
    const auto [bulk, finite] = step_ops_->sum_finite(*lyap_bulk_);
    local_bulk = finite ? bulk : std::numeric_limits<double>::quiet_NaN();
    for (int a = 0; a < n_fields(); ++a) {
      const double kappa = model_->gradient_coeff(a);
      if (kappa == 0.0) continue;
      forward(u_[a], *lyap_hat_);
      local_grad += step_ops_->gradient_sum(grid_, *lyap_hat_, kappa);
    }
  }

  // One packed MPI reduction.
  double local[2] = {local_bulk, local_grad};
  double global[2] = {0.0, 0.0};
  MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, comm);
  const double bulk = global[0];
  const double grad = global[1];

  const double dV = grid_.dx * grid_.dy * grid_.dz;
  const double cells =
      static_cast<double>(grid_.Nx) * static_cast<double>(grid_.Ny) *
      static_cast<double>(grid_.Nz);
  return bulk * dV + grad * (dV / cells);
}

StateDiagnostics StabilizedSemiImplicit::state_diagnostics(int a) const {
  double sum = 0.0;
  bool finite = true;
  bool ok = true;
  std::string message;
  try {
    const auto& state = field(a);
    const auto local = step_ops_->sum_finite(state);
    sum = local.first;
    finite = local.second;
  } catch (const std::exception& error) {
    ok = false;
    message = std::string("state diagnostics: ") + error.what();
  }
  const double local[] = {ok ? sum : 0.0, finite ? 0.0 : 1.0, ok ? 0.0 : 1.0};
  double global[3]{};
  // Sanctioned opaque MPI boundary, consistent with lyapunov().
  MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_SUM, core::to_mpi_comm(mpi_comm_));
  if (global[2] != 0.0) {
    throw std::runtime_error(core::collective_failure(ok, message, mpi_comm_));
  }
  finite = global[1] == 0.0;
  return {finite ? global[0] * (grid_.dx * grid_.dy * grid_.dz)
                 : std::numeric_limits<double>::quiet_NaN(), finite};
}

FftKind StabilizedSemiImplicit::fft_kind() const noexcept {
  return step_ops_->hermitian ? FftKind::R2C : FftKind::C2C;
}

std::vector<Field<double>> StabilizedSemiImplicit::stage_host_state() const {
  std::vector<Field<double>> staging;
  core::collective_guard(mpi_comm_, "checkpoint write buffers", [&] {
    staging.reserve(u_.size());
    for (std::size_t a = 0; a < u_.size(); ++a) {
      const auto name = "u" + std::to_string(a);
      step_ops_->check_restart_field(u_[a]);
      staging.emplace_back(name, lnx(), lny(), lnz());
      staging.back().copy_from(u_[a]);
    }
  });
  return staging;
}

void StabilizedSemiImplicit::check_restart_target() const {
  core::collective_guard(mpi_comm_, "checkpoint read buffers", [&] {
    for (const auto& f : u_) {
      step_ops_->check_restart_field(f);
    }
  });
}

void StabilizedSemiImplicit::restore_host_state(
    const std::vector<Field<double>>& host_fields, double time,
    const std::string& path, const CheckpointInfo& info,
    const CheckpointRestartOptions& options) {
  core::collective_guard(mpi_comm_, "restore_host_state preflight", [&] {
    if (host_fields.size() != u_.size()) {
      throw std::invalid_argument(
          "restore_host_state: field count does not match solver");
    }
    for (std::size_t a = 0; a < u_.size(); ++a) {
      if (host_fields[a].residency() != FieldResidency::Host) {
        throw std::invalid_argument(
            "restore_host_state: staged fields must be Host-resident");
      }
      if (host_fields[a].shape3() != u_[a].shape3()) {
        throw std::invalid_argument(
            "restore_host_state: staged field shape does not match solver");
      }
    }
  });
  if (cuda_execution()) {
    // Validation, device allocations, uploads, and all metadata allocations
    // must finish before publishing any state. The Device stage caches references
    // to these Field handles; keep their addresses stable.
    cuda_guard("CUDA restart payload", [&] {
      for (const auto& f : host_fields) {
        if (!std::all_of(f.data(), f.data() + f.size(),
                         [](double x) { return std::isfinite(x); })) {
          throw std::runtime_error(
              "read_checkpoint: nonfinite CUDA restart payload");
        }
      }
    });
    std::vector<Field<double>> candidates;
    CheckpointInfo recorded;
    std::string recorded_path;
    cuda_guard("CUDA restart candidates", [&] {
      candidates.reserve(u_.size());
      for (std::size_t a = 0; a < u_.size(); ++a) {
        candidates.emplace_back("u_" + std::to_string(a), lnx(), lny(), lnz(),
                                FieldResidency::Device);
        candidates.back().copy_from(host_fields[a]);
      }
      recorded = info;
      recorded_path = path;
    });
    static_assert(std::is_nothrow_swappable_v<Field<double>>);
    static_assert(std::is_nothrow_move_assignable_v<CheckpointInfo>);
    for (std::size_t a = 0; a < u_.size(); ++a) std::swap(u_[a], candidates[a]);
    time_ = time;
    reset_checkpoint_history();
    restart_info_ = std::move(recorded);
    restart_options_ = options;
    restart_path_ = std::move(recorded_path);
    return;
  }
  CheckpointInfo recorded;
  std::string recorded_path;
  core::collective_guard(mpi_comm_, "restore_host_state metadata", [&] {
    recorded = info;
    recorded_path = path;
  });
  static_assert(std::is_nothrow_move_assignable_v<CheckpointInfo>);
  for (std::size_t a = 0; a < u_.size(); ++a) {
    u_[a].copy_from(host_fields[a]);
  }
  time_ = time;
  reset_checkpoint_history();
  restart_info_ = std::move(recorded);
  restart_options_ = options;
  restart_path_ = std::move(recorded_path);
}

void StabilizedSemiImplicit::save_checkpoint(const std::string& path) const {
  save_solver_checkpoint(*this, path);
}

void StabilizedSemiImplicit::load_checkpoint(const std::string& path) {
  load_solver_checkpoint(*this, path, CheckpointRestartOptions{});
}

IntegrationMetadata StabilizedSemiImplicit::integration_metadata() const {
  IntegrationMetadata data;
  data.version = IntegrationMetadata::kCurrentVersion;
  data.scheme = "stabilized_semi_implicit";
  data.filter = dealias_ ? "legacy_two_thirds_v1" : "none";
  data.dt = dt_;
  data.substeps = substeps_;
  data.history = "not_required";
  return data;
}

void StabilizedSemiImplicit::reset_checkpoint_history() noexcept {}

CheckpointHistoryPayload StabilizedSemiImplicit::stage_checkpoint_history() const {
  return {};
}

void StabilizedSemiImplicit::restore_checkpoint_history(
    const CheckpointHistoryPayload& /*payload*/) {}

CheckpointInfo StabilizedSemiImplicit::load_checkpoint(
    const std::string& path, const CheckpointRestartOptions& options) {
  return load_solver_checkpoint(*this, path, options);
}

std::string StabilizedSemiImplicit::run_manifest(
    const std::string& driver_json) const {
  return build_run_manifest(*this, driver_json);
}

void StabilizedSemiImplicit::write_run_manifest(
    const std::string& path, const std::string& driver_json) const {
  alouette::write_run_manifest(*this, path, driver_json);
}

}  // namespace alouette
