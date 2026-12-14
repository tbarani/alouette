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
#ifdef ALOUETTE_HAVE_GPU
    if (distributed_cuda) {
      for (const auto& f : u) detail::DeviceStep::check_restart_field(f);
    }
#else
    (void)u;
#endif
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
#ifdef ALOUETTE_HAVE_GPU
  // Check execution before branching into mutually incompatible plan collectives.
  // Sanctioned opaque MPI boundary.
  const auto comm = core::to_mpi_comm(mpi_comm_);
  int ranks = 1;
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
#endif
  if (exec == ExecutionKind::Host && transport != CudaTransport::Staged)
    throw std::invalid_argument("CUDA transport requires CUDA execution");
  int nf = 0;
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

  // D2 (docs/DESIGN_THERMAL_FLUX_TRANSPORT.md): the flux is built from the
  // derivative view, so `has_flux(a)` on a model that did not declare
  // `needs_gradients()` would assemble the flux from absent derivatives. Refuse
  // the combination HERE, loudly, rather than throwing mid-stage or -- worse --
  // treating whatever the derivative views hold as physics.
  if (!model.needs_gradients()) {
    for (int a = 0; a < nf; ++a) {
      if (model.has_flux(a)) {
        throw std::invalid_argument(
            "StabilizedSemiImplicit: field " + std::to_string(a) +
            " declares has_flux() but the model does not declare "
            "needs_gradients(); the flux needs at least the first derivatives");
      }
    }
  }
  });

  // The FFT backend owns the pencil decomposition. Its LOCAL box is the only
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
  std::array<int, 3> real_shape{}, spectral_shape{}, out_low{};
  FieldResidency residency = FieldResidency::Host;
  switch (exec) {
    case ExecutionKind::Host:
      fft_ = make_heffte_backend(kind, grid_.Nx, grid_.Ny, grid_.Nz, mpi_comm_);
      out_low = fft_->outbox_low();
      for (int c = 0; c < 3; ++c) {
        real_shape[c] = fft_->inbox_high()[c] - fft_->inbox_low()[c] + 1;
        spectral_shape[c] = fft_->outbox_high()[c] - out_low[c] + 1;
      }
      break;
    case ExecutionKind::Cuda: {
#ifdef ALOUETTE_HAVE_GPU
      std::optional<detail::CudaThermodynamics> hooks;
      std::string physics;
      cuda_guard("CUDA model preflight", [&] {
        // Hand-written families first: their factory is the one that can carry a
        // runtime parameter pack. The generated registry is the loud fallback.
        hooks = detail::cuda_handwritten(model);
        if (!hooks) hooks = detail::cuda_thermodynamics(model);
        if (model.needs_gradients() ? hooks->density3 == nullptr : hooks->density == nullptr)
          throw std::invalid_argument("CUDA thermodynamics: missing required density hook");
        for (int a = 0; a < model.n_fields(); ++a)
          if (model.has_flux(a) && hooks->flux == nullptr)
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
      FieldFft plan(kind, {grid_.Nx, grid_.Ny, grid_.Nz}, mpi_comm_,
                    ExecutionKind::Device, transport);
      real_shape = plan.real_shape();
      spectral_shape = plan.spectral_shape();
      out_low = plan.origin();
      grid_.ox0 = out_low[0];
      grid_.oy0 = out_low[1];
      grid_.oz0 = out_low[2];
      cuda_guard("CUDA spectral metadata allocation", [&] {
        cuda_ = std::make_unique<detail::DeviceStep>(grid_, std::move(*hooks), kind, std::move(plan));
      });
      residency = FieldResidency::Cuda;
      break;
#else
      throw std::invalid_argument("StabilizedSemiImplicit: CUDA requires ALOUETTE_WITH_GPU=ON");
#endif
    }
    default:
      throw std::invalid_argument("StabilizedSemiImplicit: unknown execution kind");
  }
  // Under r2c the outbox and inbox origins coincide (checked by the backend).
  grid_.ox0 = out_low[0];
  grid_.oy0 = out_low[1];
  grid_.oz0 = out_low[2];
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

  derivs_.n_fields = nf;
  derivs_.dim = (grid_.Nz > 1) ? 3 : 2;
#ifdef ALOUETTE_HAVE_GPU
  need_derivs_ = model.needs_gradients();
  bool any_flux = false;
  for (int a = 0; a < nf; ++a) any_flux = any_flux || model.has_flux(a);
  if (cuda_) {
    in_cplx_ = std::make_unique<Spectrum>("in_cplx", snx, sny, snz, residency);
    if (need_derivs_) {
      grad_.reserve(static_cast<std::size_t>(nf) * derivs_.dim);
      lap_.reserve(static_cast<std::size_t>(nf));
      for (int a = 0; a < nf; ++a) {
        for (int c = 0; c < derivs_.dim; ++c)
          grad_.emplace_back("grad_" + std::to_string(a) + "_" + std::to_string(c),
                             nx, ny, nz, residency);
        lap_.emplace_back("lap_" + std::to_string(a), nx, ny, nz, residency);
      }
      for (const Field<double>& g : grad_) derivs_.grad.push_back(std::cref(g));
      for (const Field<double>& l : lap_) derivs_.lap.push_back(std::cref(l));
      for (Field<double>& g : grad_) detail::DeviceStep::zero(g);
      for (Field<double>& l : lap_) detail::DeviceStep::zero(l);
    }
    if (any_flux) {
      flux_.reserve(static_cast<std::size_t>(nf) * derivs_.dim);
      for (int b = 0; b < nf; ++b) {
        const bool active = model.has_flux(b);
        for (int c = 0; c < derivs_.dim; ++c) {
          flux_.emplace_back("flux_" + std::to_string(b) + "_" + std::to_string(c),
                             active ? nx : 0, active ? ny : 0, active ? nz : 0, residency);
        }
      }
      for (Field<double>& f : flux_) {
        if (f.size() > 0) detail::DeviceStep::zero(f);
      }
    }
    cuda_->band = ubl_view();
    cuda_->density = nloc_view();
    cuda_->grad = derivs_.grad;
    cuda_->lap = derivs_.lap;
    for (int a = 0; a < nf; ++a) {
      detail::DeviceStep::zero(u_[a]);
      cuda_->state.emplace_back(std::cref(u_[a]));
      cuda_->model.symbols(cuda_->model.parameters.get(), a, cuda_->k2, Lhat_[a], Phat_[a]);
    }
  }
#endif
  });
  if (cuda_) return;  // Device derivative/flux buffers were allocated above.
  in_cplx_ =
      std::make_unique<Field<std::complex<double>>>("in_cplx", snx, sny, snz);

  // Derivatives, allocated ONLY when the model asked for them: the cost is one
  // extra inverse transform per component per field per stage, and every
  // constant-coefficient model would pay it for nothing.
  need_derivs_ = model.needs_gradients();
  // 2D is Nz == 1, and the z-derivative of anything is then identically zero.
  // The GLOBAL Nz decides, NOT this rank's slab depth: `nz` is the backend's
  // local box, so a decomposition that leaves ONE z-plane per rank would
  // otherwise allocate only x/y gradients while the spectral Laplacian kept the
  // z wavenumbers -- every z chain-rule term of a derivative-taking model
  // silently dropped (audit F01, pinned by thermal.phase_field_3d).
  if (need_derivs_) {
    grad_.reserve(static_cast<std::size_t>(nf) * derivs_.dim);
    lap_.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      for (int c = 0; c < derivs_.dim; ++c) {
        grad_.emplace_back("grad_" + std::to_string(a) + "_" +
                               std::to_string(c),
                           nx, ny, nz);
      }
      lap_.emplace_back("lap_" + std::to_string(a), nx, ny, nz);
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
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
        g.host(ijk.i, ijk.j, ijk.k) = 0.0;
      });
    }
    for (Field<double>& l : lap_) {
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
        l.host(ijk.i, ijk.j, ijk.k) = 0.0;
      });
    }
  }

  // Flux buffers (F02), allocated ONLY when some field opts in via
  // Model::has_flux: the layout is the FULL n_fields * dim, indexed
  // a * dim + c (D3's buffer contract -- uniform indexing), with 0-size
  // (0, 0, 0) placeholder slabs for non-opting fields so only opting fields
  // allocate dim * real_bytes. A model without the hook allocates nothing and
  // runs no extra transform or arithmetic, so its path stays byte-identical.
  // The active buffers are zeroed here; the model fills only the slabs of the
  // fields it declared.
  bool any_flux = false;
  for (int a = 0; a < nf; ++a) {
    any_flux = any_flux || model.has_flux(a);
  }
  if (any_flux) {
    flux_.reserve(static_cast<std::size_t>(nf) * derivs_.dim);
    for (int b = 0; b < nf; ++b) {
      const bool active = model.has_flux(b);
      for (int c = 0; c < derivs_.dim; ++c) {
        flux_.emplace_back(
            "flux_" + std::to_string(b) + "_" + std::to_string(c),
            active ? nx : 0, active ? ny : 0, active ? nz : 0,
            FieldResidency::Host);
      }
    }
    for (Field<double>& f : flux_) {
      if (f.size() == 0) continue;
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
        f.host(ijk.i, ijk.j, ijk.k) = 0.0;
      });
    }
  }

  Runtime::for_each_3d(snx, sny, snz, [&](Index3D ijk) {
    work_hat_->host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
    in_cplx_->host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
  });
  for (int a = 0; a < nf; ++a) {
    // Real buffers over the inbox extents ...
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
      u_[a].host(ijk.i, ijk.j, ijk.k) = 0.0;
      ubl_[a].host(ijk.i, ijk.j, ijk.k) = 0.0;
      nloc_[a].host(ijk.i, ijk.j, ijk.k) = 0.0;
      src_[a].host(ijk.i, ijk.j, ijk.k) = 0.0;
    });
    // ... spectral buffers over the OUTBOX extents (halved along x under r2c).
    Runtime::for_each_3d(snx, sny, snz, [&](Index3D ijk) {
      uhat_[a].host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
      nhat_[a].host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
      Lhat_[a].host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
      Phat_[a].host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
    });
    // Both symbols are written by the model over the buffer's own (outbox)
    // extents and read wavenumbers at the GLOBAL index.
    model_->linear_symbol(a, grid_, Lhat_[a]);
    model_->nonlinear_symbol(a, grid_, Phat_[a]);
  }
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
  for (int a = 0; a < report.n_fields; ++a) {
    if (model_->has_flux(a)) {
      ++report.flux_fields;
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
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    report.shared_spectral_bytes += cuda_->metadata_bytes();
    report.execution = "cuda";
    report.cuda_fft_workspace_bytes = cuda_->fft.workspace_bytes();
    report.cuda_restart_host_staging_bytes = 2 * report.state_payload_bytes;
    report.cuda_restart_candidate_bytes = report.state_payload_bytes;
  }
#endif
  report.derivative_bytes = (grad_.size() + lap_.size()) * real_bytes;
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
  report.nonlinear_forward = nf;
  report.state_inverse = nf;
  report.derivative_inverse =
      need_derivs_ ? nf * static_cast<std::size_t>(derivs_.dim + 1) : 0;
  report.flux_forward = static_cast<std::size_t>(report.flux_fields) *
                        static_cast<std::size_t>(derivs_.dim);
  report.source_forward = model_->has_source() ? nf : 0;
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
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_->copy_filtered(f, f, true);
    return;
  }
#endif
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  // Dealiasing is a rule about GLOBAL modes, so the cut uses the offsets -- of
  // the OUTBOX, because this filter runs on spectral buffers. Under r2c x is
  // never split and outbox_low() == inbox_low(), but the code reads the
  // spectral box it is actually filtering rather than assuming the equality
  // (docs/DESIGN_R2C.md D2).
  const std::array<int, 3> low = fft_->outbox_low();
  const int ox = low[0];
  const int oy = low[1];
  const int oz = low[2];
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    if (detail::filtered_mode(ox + ijk.i, grid_.Nx) ||
        detail::filtered_mode(oy + ijk.j, grid_.Ny) ||
        detail::filtered_mode(oz + ijk.k, grid_.Nz)) {
      f.host(ijk.i, ijk.j, ijk.k) = std::complex<double>(0.0, 0.0);
    }
  });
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
    validate_step_args(mpi_comm_, distributed_cuda_, u_, h,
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
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) Kokkos::DefaultExecutionSpace().fence();
#endif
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
  validate_step_args(mpi_comm_, distributed_cuda_, u_, h, t);
  forward_state();
  compute_nhat(t);
  // t is the stage START. apply_update also receives it so a corrector can
  // evaluate time-dependent terms at the stage END t + h, which the outer
  // clock time_ cannot give during substeps (audit F06).
  apply_update(h, t);
  inverse_state();
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) Kokkos::DefaultExecutionSpace().fence();
#endif
}

void StabilizedSemiImplicit::forward_state() {
  const int nf = n_fields();
  for (int a = 0; a < nf; ++a) {
    // The LIVE state goes in directly: FftBackend::forward is read-only on its
    // real input and both backends guarantee it (c2c embeds the reals into a
    // complex scratch; r2c copies them into an internal real scratch, because
    // FFTW's r2c executor otherwise rewrites the input it is handed on a
    // single-pencil line -- pinned by fft.r2c_input_preserved). This used to
    // stage through a solver-owned copy while that guarantee was missing.
    forward(u_[a], uhat_[a]);
  }
}

void StabilizedSemiImplicit::forward(const Field<double>& in, Spectrum& out) const {
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_->fft.forward_unchecked(in, out);
    return;
  }
#endif
  fft_->forward(in.data(), out.data());
}

void StabilizedSemiImplicit::inverse(const Spectrum& in, Field<double>& out) const {
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_->fft.inverse_unchecked(in, out);
    return;
  }
#endif
  fft_->inverse(in.data(), out.data());
}

void StabilizedSemiImplicit::compute_derivs(
    int a, const Field<std::complex<double>>& src_hat) {
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_->laplacian_symbol(src_hat, *in_cplx_);
    inverse(*in_cplx_, lap_[static_cast<std::size_t>(a)]);
    for (int c = 0; c < derivs_.dim; ++c) {
      cuda_->derivative_symbol(c, src_hat, *in_cplx_);
      inverse(*in_cplx_, grad_[static_cast<std::size_t>(a) * derivs_.dim + c]);
    }
    return;
  }
#endif
  // SPECTRAL extents: src_hat and in_cplx_ are outbox buffers (halved along x
  // under r2c), while the results lap_/grad_ are real and inbox-sized.
  const int nx = snx();
  const int ny = sny();
  const int nz = snz();
  const int ox = grid_.ox0;
  const int oy = grid_.oy0;
  const int oz = grid_.oz0;

  // lap u -> -k^2 uhat. ksq() uses the GLOBAL index, like every other spectral
  // quantity here (AGENTS.md: a local-index-only ksq collapses everything to
  // k = 0 at np = Ny).
  Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
    const double k2 = grid_.ksq(ijk.i, ijk.j, ijk.k);
    in_cplx_->host(ijk.i, ijk.j, ijk.k) =
        std::complex<double>(-k2, 0.0) * src_hat.host(ijk.i, ijk.j, ijk.k);
  });
  fft_->inverse(in_cplx_->data(), lap_[static_cast<std::size_t>(a)].data());

  for (int c = 0; c < derivs_.dim; ++c) {
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
      double kc = 0.0;
      switch (c) {
        case 0:
          kc = grid_.kx[static_cast<std::size_t>(ox + ijk.i)];
          break;
        case 1:
          kc = grid_.ky[static_cast<std::size_t>(oy + ijk.j)];
          break;
        default:
          kc = grid_.kz[static_cast<std::size_t>(oz + ijk.k)];
          break;
      }
      in_cplx_->host(ijk.i, ijk.j, ijk.k) =
          std::complex<double>(0.0, kc) * src_hat.host(ijk.i, ijk.j, ijk.k);
    });
    fft_->inverse(in_cplx_->data(),
                  grad_[static_cast<std::size_t>(a) * derivs_.dim + c].data());
  }
}

void StabilizedSemiImplicit::compute_nhat(double t) {
  const int nf = n_fields();
  // Every buffer touched in this function is spectral except the inverse
  // targets (ubl_, nloc_ are written by the backend / the model): the copy
  // from uhat_, the dealiasing, the P_a multiply, the flux accumulation and
  // the source all run over the OUTBOX extents (docs/DESIGN_R2C.md A2).
  const int nx = snx();
  const int ny = sny();
  const int nz = snz();

  // Band-limited copies used to evaluate the nonlinear term.
  for (int a = 0; a < nf; ++a) {
    const Field<std::complex<double>>& uh = uhat_[a];
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) {
      cuda_->copy_filtered(uh, *work_hat_, dealias_);
    } else
#endif
    {
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
        work_hat_->host(ijk.i, ijk.j, ijk.k) = uh.host(ijk.i, ijk.j, ijk.k);
      });
      apply_dealias(*work_hat_);
    }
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
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    auto eval_density = [&] {
      if (need_derivs_)
        cuda_->model.density3(cuda_->model.parameters.get(), cuda_->band, derivs_.grad,
                              derivs_.lap, cuda_->density);
      else
        cuda_->model.density(cuda_->model.parameters.get(), cuda_->band, cuda_->density);
    };
    if (cuda_->model.can_fail_locally) {
      cuda_guard("CUDA nonlinear density", eval_density);
    } else {
      eval_density();
    }
  } else
#endif
  if (need_derivs_) {
    model_->explicit_rhs(ubl_view(), derivs_, nloc_view());
  } else {
    model_->explicit_rhs(ubl_view(), nloc_view());
  }

  // Spectral explicit term Nhat_a = P_a . FFT(n_a).
  for (int a = 0; a < nf; ++a) {
    forward(nloc_[a], nhat_[a]);
    const Field<std::complex<double>>& pa = Phat_[a];
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) {
      apply_dealias(nhat_[a]);
      detail::DeviceStep::multiply(nhat_[a], pa);
      continue;
    }
#endif
    apply_dealias(nhat_[a]);
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
      nhat_[a].host(ijk.i, ijk.j, ijk.k) *= pa.host(ijk.i, ijk.j, ijk.k);
    });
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
  if (!flux_.empty()) {
    Fields J = flux_view();
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) {
      auto eval_flux = [&] {
        if (cuda_->model.flux == nullptr)
          throw std::logic_error("CUDA model declares has_flux but has no device flux hook");
        cuda_->model.flux(cuda_->model.parameters.get(), cuda_->band, derivs_.grad, J);
      };
      if (cuda_->model.can_fail_locally) {
        cuda_guard("CUDA flux density", eval_flux);
      } else {
        eval_flux();
      }
    } else
#endif
    model_->flux_density(ubl_view(), derivs_, J);
    for (int a = 0; a < nf; ++a) {
      if (!model_->has_flux(a)) {
        continue;
      }
      for (int c = 0; c < derivs_.dim; ++c) {
        const Field<double>& jc =
            flux_[static_cast<std::size_t>(a) * derivs_.dim + c];
#ifdef ALOUETTE_HAVE_GPU
        if (cuda_) {
          forward(jc, *work_hat_);
          // Per-component dealias BEFORE the i k_c multiply (D3); the k=0
          // coefficient of i*k_c is exactly zero, so the assembled divergence
          // conserves structurally on any grid (audit F02).
          cuda_->copy_filtered(*work_hat_, *work_hat_, dealias_);
          cuda_->multiply_ik_inplace(c, *work_hat_);
          detail::DeviceStep::add(nhat_[a], *work_hat_);
          continue;
        }
#endif
        fft_->forward(jc.data(), work_hat_->data());
        // Per-component dealias BEFORE the i k_c multiply: the truncation mask
        // commutes with the diagonal i k_c symbol, so this is exactly
        // equivalent to dealiasing the assembled sum (D3) -- and it is the
        // same policy the density path applies to FT(n_a). The k_c are read at
        // the GLOBAL index by apply_d{c} (M2 lesson: a local-index-only symbol
        // collapses everything to k = 0 at np = Ny).
        apply_dealias(*work_hat_);
        switch (c) {
          case 0:
            grid_.apply_dx(*work_hat_);
            break;
          case 1:
            grid_.apply_dy(*work_hat_);
            break;
          default:
            grid_.apply_dz(*work_hat_);
            break;
        }
        const Field<std::complex<double>>& jh = *work_hat_;
        Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
          nhat_[a].host(ijk.i, ijk.j, ijk.k) += jh.host(ijk.i, ijk.j, ijk.k);
        });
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
        const Field<std::complex<double>>& sh = cache_entry->hat[static_cast<std::size_t>(a)];
#ifdef ALOUETTE_HAVE_GPU
        if (cuda_) {
          detail::DeviceStep::add(nhat_[a], sh);
          continue;
        }
#endif
        Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
          nhat_[a].host(ijk.i, ijk.j, ijk.k) += sh.host(ijk.i, ijk.j, ijk.k);
        });
      }
      return;
    }

    if (cache_entry != nullptr && cache_entry->hat.empty()) {
      const auto residency = uhat_[0].residency();
      cache_entry->hat.reserve(static_cast<std::size_t>(nf));
      for (int a = 0; a < nf; ++a) {
        cache_entry->hat.emplace_back("abm_src_hat_" + std::to_string(a), nx, ny, nz, residency);
      }
    }

#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) {
      auto eval_sources = [&] {
        for (int a = 0; a < nf; ++a) {
          cuda_->model.source(cuda_->model.parameters.get(), a, grid_, t, src_[a]);
        }
      };
      if (cuda_->model.can_fail_locally) {
        cuda_guard("CUDA source", eval_sources);
      } else {
        eval_sources();
      }
      for (int a = 0; a < nf; ++a) {
        forward(src_[a], *work_hat_);
        if (cache_entry != nullptr) {
          detail::DeviceStep::copy_spectrum(
              *work_hat_, cache_entry->hat[static_cast<std::size_t>(a)]);
        }
        detail::DeviceStep::add(nhat_[a], *work_hat_);
      }
      if (cache_entry != nullptr) {
        cache_entry->populated = true;
      }
      return;
    }
#endif
    for (int a = 0; a < nf; ++a) {
      model_->source(a, grid_, t, src_[a]);
      forward(src_[a], *work_hat_);
      const Field<std::complex<double>>& sh = *work_hat_;
      if (cache_entry != nullptr) {
        cache_entry->hat[static_cast<std::size_t>(a)].copy_from(sh);
      }
      Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
        nhat_[a].host(ijk.i, ijk.j, ijk.k) += sh.host(ijk.i, ijk.j, ijk.k);
      });
    }
    if (cache_entry != nullptr) {
      cache_entry->populated = true;
    }
  }
}

void StabilizedSemiImplicit::inverse_state() {
  const int nf = n_fields();
  for (int a = 0; a < nf; ++a) {
    inverse(uhat_[a], u_[a]);
  }
}

detail::DeviceStep* StabilizedSemiImplicit::cuda_step() noexcept {
  return cuda_.get();
}

bool StabilizedSemiImplicit::cuda_execution() const noexcept {
  return cuda_ != nullptr;
}

void StabilizedSemiImplicit::apply_update(double h, double) {
  // The stage time is unused by the base rule: the manufactured source was
  // already folded into nhat_ by compute_nhat(t). It is in the signature for
  // subclasses whose corrector evaluates the source at the stage END t + h
  // (audit F06). Named parameters live in the header.
  const int nf = n_fields();
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    for (int a = 0; a < nf; ++a) {
      detail::DeviceStep::update(uhat_[a], nhat_[a], Lhat_[a], h, S_[a]);
    }
    return;
  }
#endif
  // uhat_, nhat_ and Lhat_ are all spectral: outbox extents.
  const int nx = snx();
  const int ny = sny();
  const int nz = snz();
  for (int a = 0; a < nf; ++a) {
    const double S = S_[a];
    const Field<std::complex<double>>& la = Lhat_[a];
    const detail::StabilizedMath formula{h, S, 1.0 + S * h};
    Runtime::for_each_3d(nx, ny, nz, [&](Index3D ijk) {
      auto& state = uhat_[a].host(ijk.i, ijk.j, ijk.k);
      const auto density = nhat_[a].host(ijk.i, ijk.j, ijk.k);
      const std::complex<double> num{formula.numerator(state.real(), density.real()),
                                     formula.numerator(state.imag(), density.imag())};
      const double den = formula.denominator(la.host(ijk.i, ijk.j, ijk.k).real());
      state = num / den;
    });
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
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    cuda_guard("CUDA Lyapunov bulk", [&] {
      cuda_->model.bulk(cuda_->model.parameters.get(), cuda_->state, *lyap_bulk_);
      const auto [bulk, finite] = detail::DeviceStep::sum_finite(*lyap_bulk_);
      local_bulk = finite ? bulk : std::numeric_limits<double>::quiet_NaN();
    });
    for (int a = 0; a < n_fields(); ++a) {
      const auto kappa = cuda_->model.kappa[a];
      if (kappa == 0.0) continue;
      forward(u_[a], *lyap_hat_);
      local_grad += cuda_->gradient_sum(grid_, *lyap_hat_, kappa);
    }
  } else
#endif
  host_lyapunov_sums(local_bulk, local_grad);

  // One packed MPI reduction. The Host path retains its serial local summation
  // order; CUDA's device-local reduction can differ in the last bits.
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

void StabilizedSemiImplicit::host_lyapunov_sums(double& local_bulk, double& local_grad) const {
  const int nx = lnx();
  const int ny = lny();
  const int nz = lnz();
  // The gradient sum runs over the SPECTRAL buffer, whose extents differ from
  // the real ones under r2c (Nx/2+1 stored modes along x).
  const int snx = this->snx();
  const int sny = this->sny();
  const int snz = this->snz();
  const int nf = n_fields();
  ConstFields v;
  v.reserve(u_.size());
  for (const auto& f : u_) {
    v.emplace_back(std::cref(f));
  }

  // ---- bulk term: int f(u) dV -------------------------------------------
  model_->bulk_density(v, *lyap_bulk_);
  // The local sums are SERIAL on purpose: they accumulate into a single double,
  // which a Kokkos parallel_for over an OpenMP host space would race on. (The
  // elementwise writes above are safe under parallel_for; reductions are not.)
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local_bulk += lyap_bulk_->host(i, j, k);
      }
    }
  }

  // ---- gradient term: (kappa_a/2) int |grad u_a|^2 dV, spectral ----------
  //
  // HERMITIAN WEIGHTS (docs/DESIGN_R2C.md D6/A4). Under c2c every mode is
  // stored once, so the plain sum over the buffer is the full-spectrum sum.
  // Under r2c the half spectrum stores each Hermitian pair once: the stored
  // sum with weight 1 on the self-conjugate set (kx = 0, and kx = Nx/2 for even
  // Nx) and weight 2 elsewhere equals the full-spectrum sum (measured to
  // 1.8e-16 in lane A's fft.r2c_roundtrip). NEVER double the Nyquist column:
  // it is stored once and weighted once. The weights multiply per MODE, and
  // the cells normalisation below stays the REAL Nx*Ny*Nz count (heFFTe's
  // scale::full uses the real count).
  const bool hermitian = (fft_->half_axis() == 0);
  for (int a = 0; a < nf; ++a) {
    const double kappa = model_->gradient_coeff(a);
    if (kappa == 0.0) {
      continue;  // nothing to add, and no need to transform
    }
    // The LIVE state goes straight in: the backend guarantees its real input is
    // read-only (see forward_state and fft.r2c_input_preserved), so this
    // logically-const call cannot corrupt the state it measures.
    fft_->forward(u_[a].data(), lyap_hat_->data());
    for (int k = 0; k < snz; ++k) {
      for (int j = 0; j < sny; ++j) {
        for (int i = 0; i < snx; ++i) {
          // ksq uses the GLOBAL index (grid_.ox0 + i, ...), which is what makes
          // the sum decomposition-independent.
          const double k2 = grid_.ksq(i, j, k);
          double weight = 1.0;
          if (hermitian) {
            const int gx = grid_.ox0 + i;  // stored half: x is never split
            const bool self_conjugate =
                (gx == 0) || (grid_.Nx % 2 == 0 && gx == grid_.Nx / 2);
            weight = self_conjugate ? 1.0 : 2.0;
          }
          const std::complex<double> h = lyap_hat_->host(i, j, k);
          local_grad += weight * 0.5 * kappa * k2 *
                        (h.real() * h.real() + h.imag() * h.imag());
        }
      }
    }
  }
}

StateDiagnostics StabilizedSemiImplicit::state_diagnostics(int a) const {
  double sum = 0.0;
  bool finite = true;
  bool ok = true;
  std::string message;
  try {
    const auto& state = field(a);
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) {
      const auto local = detail::DeviceStep::sum_finite(state);
      sum = local.first;
      finite = local.second;
    } else
#endif
    {
      const auto* values = state.data();
      for (std::size_t i = 0; i < state.size(); ++i) {
        if (std::isfinite(values[i])) sum += values[i];
        else finite = false;
      }
    }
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
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) return cuda_->hermitian ? FftKind::R2C : FftKind::C2C;
#endif
  return fft_->half_axis() == 0 ? FftKind::R2C : FftKind::C2C;
}

std::vector<Field<double>> StabilizedSemiImplicit::stage_host_state() const {
  std::vector<Field<double>> staging;
  core::collective_guard(mpi_comm_, "checkpoint write buffers", [&] {
    staging.reserve(u_.size());
    for (std::size_t a = 0; a < u_.size(); ++a) {
      const auto name = "u" + std::to_string(a);
#ifdef ALOUETTE_HAVE_GPU
      if (cuda_) {
        detail::DeviceStep::check_restart_field(u_[a]);
      }
#endif
      staging.emplace_back(name, lnx(), lny(), lnz());
      staging.back().copy_from(u_[a]);
    }
  });
  return staging;
}

void StabilizedSemiImplicit::check_restart_target() const {
  core::collective_guard(mpi_comm_, "checkpoint read buffers", [&] {
#ifdef ALOUETTE_HAVE_GPU
    if (cuda_) {
      for (const auto& f : u_) {
        detail::DeviceStep::check_restart_field(f);
      }
    }
#endif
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
#ifdef ALOUETTE_HAVE_GPU
  if (cuda_) {
    // Validation, device allocations, uploads, and all metadata allocations
    // must finish before publishing any state. The CUDA stage caches references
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
                                FieldResidency::Cuda);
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
#endif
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
