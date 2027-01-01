// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file StabilizedSemiImplicit.cxx
 * \brief StabilizedSemiImplicit: the default integrator and the base class for
 *        the others.
 * \author Tommaso Barani
 */
#include "alouette/time/StabilizedSemiImplicit.h"
#include "time/DeviceStep.h"
#include "time/StabilizedMath.h"

#include "alouette/assembly/SpectralAssembly.h"
#include "assembly/SpectralDeviceHooks.h"
#include "alouette/core/Runtime.h"
#include "alouette/core/Collective.h"
#include "core/FieldAccess.h"
#include "core/MpiComm.h"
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

struct StepOpsRegistryState {
  std::mutex mutex;
  std::unordered_map<const StabilizedSemiImplicit*, const StepOpsBase*> entries;
};

StepOpsRegistryState& stepOpsRegistry() {
  static StepOpsRegistryState state;
  return state;
}

void registerStepOps(const StabilizedSemiImplicit* solver,
                     const StepOpsBase* ops) {
  auto& reg = stepOpsRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  reg.entries[solver] = ops;
}

void unregisterStepOps(const StabilizedSemiImplicit* solver) noexcept {
  auto& reg = stepOpsRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  reg.entries.erase(solver);
}

}  // namespace

}  // namespace detail

namespace {

void validateStepArgs(void* mpi_comm, const detail::StepOpsBase& step_ops,
                      const std::vector<Field<double>>& u,
                      const std::vector<FieldCapabilities>& caps, double h, double t) {
  auto check = [&] {
    if (!(h > 0.0) || !std::isfinite(h)) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::advance: h must be positive and finite");
    }
    if (!std::isfinite(t)) {
      throw std::invalid_argument(
          "StabilizedSemiImplicit::advance: t must be finite");
    }
    // field() exposes mutable handles. Check every slot before even the
    // first unchecked transform, including the final inverse destination.
    for (std::size_t a = 0; a < u.size(); ++a) {
      const auto& f = u[a];
      if (f.shape3() != step_ops.fft.realShape()) {
        throw std::invalid_argument("step field shape mismatch with FFT plan");
      }
      if (!caps[a].frozen && !f.writable()) {
        throw std::invalid_argument("read-only evolving step field");
      }
      step_ops.checkRestartField(f);
    }
  };
  if (step_ops.distributed) {
    core::collectiveGuard(mpi_comm, "step preflight", check);
  } else {
    check();
  }
}

void ensureBarrierSumScratch(detail::StepOpsBase& ops, int nx, int ny, int nz,
                             FieldResidency residency) {
  if (!ops.barrier_sum_scratch.empty() || ops.bulk_laws.empty()) {
    return;
  }
  bool need_any = false;
  for (const auto& law : ops.bulk_laws) {
    if (law.kind == BulkEnergyKind::MultiPhaseBarrier && law.n_fields >= 3) {
      need_any = true;
      break;
    }
  }
  if (!need_any) {
    return;
  }
  ops.barrier_sum_scratch.reserve(ops.bulk_laws.size());
  for (std::size_t b = 0; b < ops.bulk_laws.size(); ++b) {
    const auto& law = ops.bulk_laws[b];
    const bool live =
        law.kind == BulkEnergyKind::MultiPhaseBarrier && law.n_fields >= 3;
    ops.barrier_sum_scratch.emplace_back(
        "barrier_sum_" + std::to_string(b), live ? nx : 0, live ? ny : 0,
        live ? nz : 0, residency);
  }
}

detail::ConstFieldPack buildFieldPack(const std::vector<Field<double>>& ubl,
                                      ExecutionKind exec) {
  detail::ConstFieldPack pack{};
  pack.n_fields = static_cast<int>(ubl.size());
  pack.n_cells = ubl.empty() ? 0 : ubl[0].size();
  detail::dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    for (std::size_t a = 0; a < ubl.size(); ++a) {
      pack.ptrs[a] = detail::FieldAccess::view<Exec>(ubl[a], true).data();
    }
  });
  return pack;
}

std::vector<const double*> populateBarrierSums(
    detail::StepOpsBase& ops, const detail::ConstFieldPack& pack,
    std::size_t n_cells, ExecutionKind exec) {
  std::vector<const double*> ptrs(ops.bulk_laws.size(), nullptr);
  if (ops.barrier_sum_scratch.empty() || n_cells == 0) {
    return ptrs;
  }
  detail::dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    for (std::size_t b = 0; b < ops.bulk_laws.size(); ++b) {
      const auto& law = ops.bulk_laws[b];
      if (law.kind == BulkEnergyKind::MultiPhaseBarrier && law.n_fields >= 3) {
        auto bv =
            detail::FieldAccess::view<Exec>(ops.barrier_sum_scratch[b], false);
        detail::evalBarrierSumSquaresPack<Exec>(law, pack, bv.data(), n_cells);
        ptrs[b] = bv.data();
      }
    }
  });
  return ptrs;
}

void evalGroupedDensityNoFence(
    const detail::ReactionGroupPackPod& group,
    const std::vector<detail::BulkLawPod>& bulk_laws,
    const detail::ConstFieldPack& pack,
    const std::vector<const double*>& barrier_sum_ptrs, Field<double>& out,
    ExecutionKind exec) {
  detail::dispatchExec(exec, [&](auto tag) {
    using Exec = typename decltype(tag)::type;
    auto out_v = detail::FieldAccess::view<Exec>(out, false);
    if (out.size() > 0) {
      detail::evalDensityGroupPack<Exec>(group, bulk_laws, pack, out_v.data(),
                                         out.size(), true,
                                         barrier_sum_ptrs.data(), false);
    }
    detail::FieldAccess::markWritten<Exec>(out);
  });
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
  // The optional exact all-modes compensation capability, cast ONCE here: it
  // is an interface independent of Model, so Model's vtable is unchanged and
  // dynamically loaded models built against an older header set stay loadable
  // -- they simply do not provide the capability (nullptr).
  exact_linear_ = dynamic_cast<const ExactLinearCompensation*>(&model);
  // Same once-only cast pattern for the recovered-potential flux capability.
  recovered_flux_ = dynamic_cast<const RecoveredPotentialFlux*>(&model);
  // Resolve the communicator ONCE. nullptr is the documented default and means
  // "today's world behaviour", so every existing caller is byte-identical: the
  // same Runtime::mpiComm() value is used, at the same points, as before this
  // parameter existed. A serial micro handle passes MPI_COMM_SELF instead
  // (docs/DESIGN_SLOTH_COUPLING.md 2.2, 3.9), and every collective below --
  // the FFT backend, lyapunov()'s reductions and both checkpoint paths --
  // follows this member rather than re-reading the world communicator.
  mpi_comm_ = (mpi_comm != nullptr) ? mpi_comm : Runtime::mpiComm();
  // Check execution before branching into mutually incompatible plan collectives.
  // Sanctioned opaque MPI boundary.
  const auto comm = core::toMpiComm(mpi_comm_);
  int ranks = 1;
  const auto* assembled = dynamic_cast<const SpectralModel*>(&model);
  MPI_Comm_size(comm, &ranks);
  if (ranks > 1) {
    const std::array local{static_cast<int>(exec), static_cast<int>(transport),
                           static_cast<int>(assembled != nullptr),
                           static_cast<int>(recovered_flux_ != nullptr)};
    auto root = local;
    MPI_Bcast(root.data(), static_cast<int>(root.size()), MPI_INT, 0, comm);
    core::collectiveGuard(mpi_comm_, "solver execution agreement", [&] {
      if (local[2] != root[2]) {
        throw std::invalid_argument("ranks disagree on assembled vs legacy model");
      }
      if (local != root) {
        throw std::invalid_argument("ranks disagree on execution or transport");
      }
    });
    distributed_cuda_ = exec == ExecutionKind::Cuda;
  }
  if (exec == ExecutionKind::Host && transport != CudaTransport::Staged) {
    throw std::invalid_argument("CUDA transport requires CUDA execution");
  }
  int nf = 0;
  bool any_grad = false;
  bool any_lap = false;
  bool any_flux = false;
  const auto preflight = [&] {
    if (!(dt_ > 0.0) || !std::isfinite(dt_)) {
      throw std::invalid_argument("StabilizedSemiImplicit: dt must be positive and finite");
    }
    nf = model.nFields();
    if (nf <= 0) {
      throw std::invalid_argument("StabilizedSemiImplicit: model has no fields");
    }
    if (recovered_flux_ && assembled) {
      throw std::invalid_argument("Recovered flux requires a non-assembled model");
    }
    caps_.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      const FieldCapabilities cap = model.fieldCapabilities(a);
      caps_.push_back(cap);
      if (recovered_flux_) {
        const auto name = recovered_flux_->fluxPotentialName(a);
        if ((!name.empty() && (!cap.has_flux || !cap.needs_gradient)) ||
            (name.empty() && cap.has_flux && !cap.frozen)) {
          throw std::invalid_argument("Incompatible recovered flux for field " +
                                      std::to_string(a));
        }
        recovered_potential_name_.push_back(name);
      }
      any_grad = any_grad || cap.needs_gradient;
      any_lap = any_lap || cap.needs_laplacian;
      any_flux = any_flux || cap.has_flux;
    }
    // Flux evaluation reads the gradient view; a Laplacian alone is insufficient.
    const bool gradients = model.needsGradients() || any_grad;
    need_derivs_ = gradients || any_lap;
    if (!gradients && any_flux) {
      for (int a = 0; a < nf; ++a) {
        if (caps_[static_cast<std::size_t>(a)].has_flux) {
          throw std::invalid_argument(
              "StabilizedSemiImplicit: field " + std::to_string(a) +
              " declares hasFlux() but the model does not declare "
              "needsGradients(); the flux needs at least the first derivatives");
        }
      }
    }
  };
  if (ranks > 1) {
    core::collectiveGuard(mpi_comm_, "solver model preflight", preflight);
  } else {
    preflight();
  }

  if (exec != ExecutionKind::Host && exec != ExecutionKind::Cuda) {
    throw std::invalid_argument("StabilizedSemiImplicit: unknown execution kind");
  }
  if (exec == ExecutionKind::Cuda && !cudaExecutionCompiled()) {
    throw std::invalid_argument("StabilizedSemiImplicit: CUDA requires ALOUETTE_WITH_GPU=ON");
  }

  // The FFT plan owns the pencil decomposition. Its LOCAL box is the only
  // authority on how much data this rank holds; the grid is told where that
  // box sits in the global index space so that wavenumbers and dealiasing use
  // GLOBAL modes (a rank holding local j owns global mode oy0 + j). The
  // communicator is the solver's own: on the default path it is exactly
  // Runtime::mpiComm(), so the decomposition is unchanged; a micro handle
  // passes MPI_COMM_SELF and the cell decomposes over itself (one rank).
  //
  // The kind is the caller's choice (docs/DESIGN_R2C.md D7/A5) and selects
  // the transform, not the physics: for r2c the SPECTRAL box is halved along x
  // (Nx/2+1 stored modes), so the two extents are read separately below.
  if (assembled != nullptr && ranks > 1) {
    const std::array local_int{grid_.Nx, grid_.Ny, grid_.Nz, static_cast<int>(kind)};
    auto root_int = local_int;
    MPI_Bcast(root_int.data(), static_cast<int>(root_int.size()), MPI_INT, 0, comm);
    const std::array local_dbl{grid_.Lx, grid_.Ly, grid_.Lz, dt_};
    auto root_dbl = local_dbl;
    MPI_Bcast(root_dbl.data(), static_cast<int>(root_dbl.size()), MPI_DOUBLE, 0, comm);
    const bool setup_ok = (local_int == root_int) && (local_dbl == root_dbl);
    const std::string setup_err = core::collectiveFailure(
        setup_ok, setup_ok ? "" : "ranks disagree on grid extents/lengths, dt, or FftKind",
        mpi_comm_);
    if (!setup_err.empty()) {
      throw std::invalid_argument("StabilizedSemiImplicit: " + setup_err);
    }
    verifyCollectiveAgreement(assembled->resolvedSystem(), mpi_comm_);
  }

  std::optional<detail::DeviceThermodynamics> hooks;
#ifdef ALOUETTE_HAVE_GPU
  if (exec == ExecutionKind::Cuda) {
    std::string physics;
    cudaGuard("CUDA model preflight", [&] {
      // Assembled SpectralModel first, then hand-written, then generated registry.
      hooks = detail::deviceAssembledSpectral(model);
      if (!hooks) hooks = detail::deviceHandwritten(model);
      if (!hooks) hooks = detail::deviceThermodynamics(model);
      // Assembled models evaluate their resident grouped plan, not legacy callbacks.
      if (assembled == nullptr) {
        if (need_derivs_ ? hooks->density3 == nullptr : hooks->density == nullptr)
          throw std::invalid_argument("CUDA thermodynamics: missing required density hook");
        for (int a = 0; a < model.nFields(); ++a)
          if (caps_[static_cast<std::size_t>(a)].has_flux && hooks->flux == nullptr)
            throw std::invalid_argument("CUDA thermodynamics: missing required flux hook");
      }
      if (model.hasSource() && hooks->source == nullptr)
        throw std::invalid_argument("CUDA thermodynamics: missing required source hook");
      if (distributed_cuda_) physics = canonicalPhysicsDefinition(model.physicsDefinition());
    });
    if (distributed_cuda_) {
      const std::array local{grid_.Lx, grid_.Ly, grid_.Lz, dt_};
      auto reference = local;
      MPI_Bcast(reference.data(), static_cast<int>(reference.size()), MPI_DOUBLE, 0, comm);
      int length = 0;
      cudaGuard("CUDA model agreement", [&] {
        if (physics.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
          throw std::invalid_argument("physics definition exceeds MPI count limit");
        length = static_cast<int>(physics.size());
        if (local != reference) throw std::invalid_argument("ranks disagree on grid lengths or dt");
      });
      MPI_Bcast(&length, 1, MPI_INT, 0, comm);
      auto root = std::string{};
      cudaGuard("CUDA model agreement buffer", [&] {
        root = physics;
        root.resize(static_cast<std::size_t>(length));
      });
      MPI_Bcast(root.data(), length, MPI_CHAR, 0, comm);
      cudaGuard("CUDA model agreement", [&] {
        if (physics != root) throw std::invalid_argument("physics differs between ranks");
      });
    }
  }
#endif

  FieldFft plan(kind, {grid_.Nx, grid_.Ny, grid_.Nz}, mpi_comm_, exec, transport);
  const auto real_shape = plan.realShape();
  const auto spectral_shape = plan.spectralShape();
  const auto out_low = plan.origin();
  // Under r2c the outbox and inbox origins coincide (checked by the plan).
  grid_.ox0 = out_low[0];
  grid_.oy0 = out_low[1];
  grid_.oz0 = out_low[2];
  cudaGuard("CUDA spectral metadata allocation", [&] {
    step_ops_ = detail::makeStepOps(exec, grid_, std::move(hooks), kind, std::move(plan));
  });
  step_ops_->distributed = ranks > 1;
  step_ops_->has_energy = (assembled == nullptr) ? true : assembled->hasEnergy();
  if (assembled != nullptr) {
    const auto& rdata = detail::resolvedData(assembled->resolvedSystem());
    step_ops_->use_grouped_density = true;
    step_ops_->density_groups = rdata.reaction_groups;
    step_ops_->bulk_laws = rdata.bulk_laws;
    for (const auto& law : rdata.bulk_laws) {
      if (law.kind == BulkEnergyKind::GrandPotentialParabolic) {
        step_ops_->distributed_gp = step_ops_->distributed;
        break;
      }
    }
    step_ops_->derived_exprs = rdata.derived_exprs;
    step_ops_->stage_derived_mask = rdata.stage_derived_mask;
    step_ops_->transport_terms = rdata.transport_terms;
    for (int a = 0; a < nf; ++a) {
      step_ops_->slot_group_offset[a] = rdata.slot_group_offset[a];
      step_ops_->slot_group_count[a] = rdata.slot_group_count[a];
      step_ops_->transport_reference[a] = rdata.transport_reference[a];
    }
  }
  const FieldResidency residency = step_ops_->residency();
  const auto [nx, ny, nz] = real_shape;
  const auto [snx, sny, snz] = spectral_shape;

  cudaGuard("CUDA solver buffers", [&] {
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
  step_ops_->zeroSpectrum(*work_hat_);
  step_ops_->zeroSpectrum(*in_cplx_);

  derivs_.n_fields = nf;
  derivs_.dim = (grid_.Nz > 1) ? 3 : 2;
  // Derivatives, allocated ONLY for fields that requested them via
  // fieldCapabilities(): non-requesting fields get 0x0x0 placeholders to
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
  // fieldCapabilities().has_flux: the layout is the FULL n_fields * dim,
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

  step_ops_->band = ublView();
  step_ops_->density = nlocView();
  step_ops_->grad = derivs_.grad;
  step_ops_->lap = derivs_.lap;
  for (int a = 0; a < nf; ++a) {
    detail::StepOpsBase::zero(u_[a]);
    detail::StepOpsBase::zero(ubl_[a]);
    detail::StepOpsBase::zero(nloc_[a]);
    detail::StepOpsBase::zero(src_[a]);
    step_ops_->zeroSpectrum(uhat_[a]);
    step_ops_->zeroSpectrum(nhat_[a]);
    step_ops_->zeroSpectrum(Lhat_[a]);
    step_ops_->zeroSpectrum(Phat_[a]);
    step_ops_->state.emplace_back(std::cref(u_[a]));
#ifdef ALOUETTE_HAVE_GPU
    if (assembled && step_ops_->model.has_value()) {
      detail::fillDeviceLinearSymbol(assembled->resolvedSystem(), a, step_ops_->k2, Lhat_[a]);
      continue;
    }
#endif
    if (step_ops_->model.has_value()) {
      step_ops_->model->symbols(step_ops_->model->parameters.get(), a,
                                step_ops_->k2, Lhat_[a], Phat_[a]);
    } else {
      model_->linearSymbol(a, grid_, Lhat_[a]);
      if (!step_ops_->use_grouped_density) {
        model_->nonlinearSymbol(a, grid_, Phat_[a]);
      }
    }
  }
  });
  // A throwing model hook or field allocation skips the solver destructor.
  // Publish the non-owning counter entry only after construction succeeds.
  detail::registerStepOps(this, step_ops_.get());
}

StabilizedSemiImplicit::~StabilizedSemiImplicit() {
  detail::unregisterStepOps(this);
}

SolverWorkload StabilizedSemiImplicit::workloadReport() const {
  SolverWorkload report;
  const CheckpointIntegration integration = integrationMetadata();
  report.scheme = integration.scheme;
  report.corrector_steps = integration.corrector_steps;
  report.substeps = (substeps_ > 0) ? substeps_ : 1;
  report.n_fields = nFields();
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
  if (cudaExecution()) {
    report.shared_spectral_bytes += step_ops_->metadataBytes();
    report.execution = "device";
    report.cuda_fft_workspace_bytes = step_ops_->fft.workspaceBytes();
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
  report.scheme_history_bytes = schemeHistoryBytes();

  // One advance(): state forward, band-limited inverse, nonlinear forward,
  // state inverse, plus the derivative and flux transforms the model asked
  // for. A corrector iteration repeats the whole advance, so the per-step
  // total multiplies by (1 + corrector_steps); step() multiplies by substeps.
  report.state_forward = nf;
  report.band_limit_inverse = nf;
  report.nonlinear_forward =
      step_ops_->use_grouped_density ? step_ops_->density_groups.size()
                                     : evolving_fields;
  report.state_inverse = evolving_fields;
  report.derivative_inverse = deriv_inverses;
  report.flux_forward = active_flux_fields *
                        static_cast<std::size_t>(derivs_.dim);
  if (recovered_flux_ && active_flux_fields) {
    report.nonlinear_forward += active_flux_fields;
    if (dealias_) report.band_limit_inverse += nf;
  }
  report.source_forward = model_->hasSource() ? evolving_fields : 0;
  report.grouped_density = step_ops_->use_grouped_density;
  report.density_groups =
      step_ops_->use_grouped_density ? step_ops_->density_groups.size() : 0;
  report.hoist_substep_state_fft =
      (report.substeps > 1 && fftKind() == FftKind::R2C);
  return report;
}

ConstFields StabilizedSemiImplicit::ublView() const {
  ConstFields v;
  v.reserve(ubl_.size());
  for (const auto& f : ubl_) {
    v.emplace_back(std::cref(f));
  }
  return v;
}

Fields StabilizedSemiImplicit::nlocView() {
  Fields v;
  v.reserve(nloc_.size());
  for (auto& f : nloc_) {
    v.emplace_back(std::ref(f));
  }
  return v;
}

Fields StabilizedSemiImplicit::fluxView() {
  Fields v;
  v.reserve(flux_.size());
  for (auto& f : flux_) {
    v.emplace_back(std::ref(f));
  }
  return v;
}

void StabilizedSemiImplicit::applyDealias(
    Field<std::complex<double>>& f) const {
  if (!dealias_) {
    return;
  }
  step_ops_->copyFiltered(f, f, true);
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
    validateStepArgs(mpi_comm_, *step_ops_, u_, caps_, h,
                     time_ + static_cast<double>(nsub - 1) * h);
    if (fftKind() == FftKind::R2C) {
      forwardState();
      for (int s = 0; s < nsub; ++s) {
        const double t = time_ + static_cast<double>(s) * h;
        computeNhat(t);
        applyUpdate(h, t);
      }
      inverseState();
    } else {
      for (int s = 0; s < nsub; ++s) {
        const double t = time_ + static_cast<double>(s) * h;
        forwardState();
        computeNhat(t);
        applyUpdate(h, t);
        inverseState();
      }
    }
    if (cudaExecution()) step_ops_->fence();
    time_ += dt_;
    return;
  }
  advance(h, time_);
  time_ += dt_;
}

void StabilizedSemiImplicit::advance(double h, double t) {
  // A06 (the 2026-11-09 audit): the same predicate as the constructor and
  // setDt. `h <= 0` alone accepts +inf, and `!(h > 0)` alone accepts NaN
  // (all NaN comparisons are false). `h` scales every update and `t` feeds
  // the manufactured source, so one bad call silently corrupts every field.
  // The clock is NOT touched here: advance is the low-level stage primitive,
  // step() is the clock-advancing one.
  validateStepArgs(mpi_comm_, *step_ops_, u_, caps_, h, t);
  forwardState();
  computeNhat(t);
  // t is the stage START. applyUpdate also receives it so a corrector can
  // evaluate time-dependent terms at the stage END t + h, which the outer
  // clock time_ cannot give during substeps (audit F06).
  applyUpdate(h, t);
  inverseState();
  if (cudaExecution()) step_ops_->fence();
}

void StabilizedSemiImplicit::forwardState() {
  const int nf = nFields();
  if (nf == 0) {
    return;
  }
  if (nf == 1) {
    // Single-field fast path: avoid batch vector allocation and span dispatch.
    forward(u_[0], uhat_[0]);
    return;
  }
  std::vector<const Field<double>*> ins;
  std::vector<Spectrum*> outs;
  ins.reserve(static_cast<std::size_t>(nf));
  outs.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    // The LIVE state goes in directly: FieldFft::forwardBatchUnchecked is
    // read-only on its real inputs.
    ins.push_back(&u_[static_cast<std::size_t>(a)]);
    outs.push_back(&uhat_[static_cast<std::size_t>(a)]);
  }
  step_ops_->executed_forwards += static_cast<std::size_t>(nf);
  step_ops_->fft.forwardBatchUnchecked(ins, outs);
}

void StabilizedSemiImplicit::forward(const Field<double>& in, Spectrum& out) const {
  ++step_ops_->executed_forwards;
  step_ops_->fft.forwardUnchecked(in, out);
}

void StabilizedSemiImplicit::inverse(const Spectrum& in, Field<double>& out) const {
  ++step_ops_->executed_inverses;
  step_ops_->fft.inverseUnchecked(in, out);
}

void StabilizedSemiImplicit::computeDerivs(
    int a, const Field<std::complex<double>>& src_hat) {
  const FieldCapabilities& cap = caps_[static_cast<std::size_t>(a)];
  if (cap.needs_laplacian) {
    step_ops_->laplacianSymbol(src_hat, *in_cplx_);
    inverse(*in_cplx_, lap_[static_cast<std::size_t>(a)]);
  }
  if (cap.needs_gradient && !(recovered_flux_ && cap.has_flux)) {
    for (int c = 0; c < derivs_.dim; ++c) {
      step_ops_->derivativeSymbol(c, src_hat, *in_cplx_);
      inverse(*in_cplx_, grad_[static_cast<std::size_t>(a) * derivs_.dim + c]);
    }
  }
}

void StabilizedSemiImplicit::computeNhat(double t) {
  const int nf = nFields();
  // Every buffer touched in this function is spectral except the inverse
  // targets (ubl_, nloc_ are written by the plan / the model): the copy
  // from uhat_, the dealiasing, the P_a multiply, the flux accumulation and
  // the source all run over the OUTBOX extents (docs/DESIGN_R2C.md A2).
  const int nx = snx();
  const int ny = sny();
  const int nz = snz();

  const auto inverseStage = [&] {
    if (nf == 1) {
      inverse(uhat_[0], ubl_[0]);
    } else if (nf > 1) {
      std::vector<const Spectrum*> ins;
      std::vector<Field<double>*> outs;
      ins.reserve(static_cast<std::size_t>(nf));
      outs.reserve(static_cast<std::size_t>(nf));
      for (int a = 0; a < nf; ++a) {
        ins.push_back(&uhat_[static_cast<std::size_t>(a)]);
        outs.push_back(&ubl_[static_cast<std::size_t>(a)]);
      }
      step_ops_->executed_inverses += ins.size();
      step_ops_->fft.inverseBatchUnchecked(ins, outs);
    }
  };
  // Band-limited copies used to evaluate the nonlinear term.
  if (!need_derivs_ && !dealias_) {
    inverseStage();
  } else {
    for (int a = 0; a < nf; ++a) {
      if (dealias_) {
        step_ops_->copyFiltered(uhat_[a], *work_hat_, true);
        inverse(*work_hat_, ubl_[a]);
        // Derivatives of the SAME band-limited field the model is shown, taken from
        // the already-dealiased spectrum in work_hat_ (read-only here). Computing
        // them from ubl_ instead would reintroduce the aliasing that the filter
        // just removed.
        // Opting fields skip their own raw gradients here: their grad_ slots
        // carry the recovered potential's gradient instead (see below).
        if (need_derivs_) {
          computeDerivs(a, *work_hat_);
        }
      } else {
        inverse(uhat_[a], ubl_[a]);
        if (need_derivs_) {
          computeDerivs(a, uhat_[a]);
        }
      }
    }
  }

  detail::ConstFieldPack stage{};
  const bool prepared_stage = step_ops_->stage_derived_mask != 0 ||
                              !step_ops_->transport_terms.empty();
  if (step_ops_->use_grouped_density) {
    // Grouped-density path: evaluate each exact-key multiplier group from the
    // shared band-limited snapshot ublView(), transform, and accumulate with
    // one fused filter + scale + assign/add kernel.
    if (prepared_stage) {
      const auto prepare_stage = [&] {
        stage = detail::prepareDerivedStage(
            step_ops_->derived_exprs, step_ops_->stage_derived_mask,
            step_ops_->band, step_ops_->derived_scratch, execution(),
            step_ops_->bulk_laws);
      };
      if (step_ops_->distributed_gp) {
        core::collectiveGuard(mpi_comm_, "equation stage inputs", prepare_stage);
      } else {
        cudaGuard("equation stage inputs", prepare_stage);
      }
    }
    const detail::ConstFieldPack pack =
        prepared_stage ? stage : buildFieldPack(ubl_, execution());
    ensureBarrierSumScratch(*step_ops_, lnx(), lny(), lnz(),
                            step_ops_->residency());
    const std::size_t n_cells = ubl_.empty() ? 0 : ubl_[0].size();
    const std::vector<const double*> barrier_sum_ptrs =
        populateBarrierSums(*step_ops_, pack, n_cells, execution());

    std::vector<int> single_group_slots;
    std::vector<const Field<double>*> single_in_ptrs;
    std::vector<Spectrum*> single_out_ptrs;
    single_group_slots.reserve(static_cast<std::size_t>(nf));
    single_in_ptrs.reserve(static_cast<std::size_t>(nf));
    single_out_ptrs.reserve(static_cast<std::size_t>(nf));

    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      const int g_count = step_ops_->slot_group_count[a];
      const double reference = step_ops_->transport_reference[a];
      if (g_count == 0 && reference == 0.0) {
        step_ops_->zeroSpectrum(nhat_[a]);
      } else if (g_count == 1) {
        const auto& group = step_ops_->density_groups[static_cast<std::size_t>(
            step_ops_->slot_group_offset[a])];
        evalGroupedDensityNoFence(group, step_ops_->bulk_laws, pack,
                                  barrier_sum_ptrs, nloc_[a], execution());
        single_group_slots.push_back(a);
        single_in_ptrs.push_back(&nloc_[static_cast<std::size_t>(a)]);
        single_out_ptrs.push_back(&nhat_[static_cast<std::size_t>(a)]);
      } else {
        const int g_begin = step_ops_->slot_group_offset[a];
        for (int g = 0; g < g_count; ++g) {
          const auto& group =
              step_ops_->density_groups[static_cast<std::size_t>(g_begin + g)];
          evalGroupedDensityNoFence(group, step_ops_->bulk_laws, pack,
                                    barrier_sum_ptrs, nloc_[a], execution());
          forward(nloc_[a], *work_hat_);
          step_ops_->accumulateFilteredScaled(*work_hat_, nhat_[a], dealias_,
                                              group.const_factor,
                                              group.k2_factor, g == 0);
        }
        // The implicit symbol contains -reference*k^2. Compensate once at the
        // same explicit filter boundary as the nonlinear density, without an FFT.
        if (reference != 0.0) {
          step_ops_->accumulateFilteredScaled(uhat_[a], nhat_[a], dealias_, 0.0,
                                              reference, g_count == 0);
        }
      }
    }
    if (!single_group_slots.empty()) {
      if (single_group_slots.size() == 1) {
        forward(*single_in_ptrs[0], *single_out_ptrs[0]);
      } else {
        step_ops_->executed_forwards += single_group_slots.size();
        step_ops_->fft.forwardBatchUnchecked(single_in_ptrs, single_out_ptrs);
      }
      for (int a : single_group_slots) {
        const auto& group = step_ops_->density_groups[static_cast<std::size_t>(
            step_ops_->slot_group_offset[a])];
        const double reference = step_ops_->transport_reference[a];
        if (dealias_ || group.const_factor != 1.0 || group.k2_factor != 0.0) {
          step_ops_->accumulateFilteredScaled(nhat_[a], nhat_[a], dealias_,
                                              group.const_factor,
                                              group.k2_factor, true);
        }
        if (reference != 0.0) {
          step_ops_->accumulateFilteredScaled(uhat_[a], nhat_[a], dealias_, 0.0,
                                              reference, false);
        }
      }
    }
  } else {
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
        cudaGuard("CUDA nonlinear density", eval_density);
      } else {
        eval_density();
      }
    } else if (need_derivs_) {
      model_->explicitRhs(ublView(), derivs_, nlocView());
    } else {
      model_->explicitRhs(ublView(), nlocView());
    }

    // Spectral explicit term Nhat_a = P_a . FFT(n_a).
    std::vector<int> active_slots;
    std::vector<const Field<double>*> in_ptrs;
    std::vector<Spectrum*> out_ptrs;
    active_slots.reserve(static_cast<std::size_t>(nf));
    in_ptrs.reserve(static_cast<std::size_t>(nf));
    out_ptrs.reserve(static_cast<std::size_t>(nf));
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) {
        continue;
      }
      active_slots.push_back(a);
      in_ptrs.push_back(&nloc_[static_cast<std::size_t>(a)]);
      out_ptrs.push_back(&nhat_[static_cast<std::size_t>(a)]);
    }
    if (!active_slots.empty()) {
      if (active_slots.size() == 1) {
        forward(*in_ptrs[0], *out_ptrs[0]);
      } else {
        step_ops_->executed_forwards += active_slots.size();
        step_ops_->fft.forwardBatchUnchecked(in_ptrs, out_ptrs);
      }
      for (int a : active_slots) {
        applyDealias(nhat_[a]);
        step_ops_->multiply(nhat_[a], Phat_[a]);
      }
    }
  }

  const bool any_active_flux = std::any_of(caps_.begin(), caps_.end(), [](const auto& cap) {
    return cap.has_flux && !cap.frozen;
  });
  if (recovered_flux_ && any_active_flux) {
    // u_ can be stale during ABM corrections or hoisted substeps. Restore
    // the full stage into the now-unused band scratch before recovering mu.
    if (dealias_) inverseStage();
    const auto& full_state = step_ops_->band;
    for (int a = 0; a < nf; ++a) {
      if (!caps_[a].has_flux || caps_[a].frozen) continue;
      const auto& name = recovered_potential_name_[a];
      auto& potential = nloc_[a];  // The density already lives in nhat_.
      const auto recover = [&] {
        const bool provided = step_ops_->model
            ? step_ops_->model->derivedField(name, full_state, potential)
            : model_->derivedField(name, full_state, potential);
        if (!provided) throw std::logic_error("Missing flux potential: " + name);
      };
      if (step_ops_->model) {
        cudaGuard("CUDA recovered potential", recover);
      } else {
        recover();
      }
      forward(potential, *work_hat_);
      applyDealias(*work_hat_);
      for (int c = 0; c < derivs_.dim; ++c) {
        step_ops_->derivativeSymbol(c, *work_hat_, *in_cplx_);
        inverse(*in_cplx_, grad_[static_cast<std::size_t>(a) * derivs_.dim + c]);
      }
    }
  }

  // Flux-divergence terms (audit F02, D3). Added AFTER the P_a multiply above
  // and NOT subject to P_a: the transport is one divergence of a pointwise
  // flux, not a density. The k = 0 coefficient of sum_c i k_c FT(J_c) vanishes
  // identically, so a field with hasFlux() cannot change its total on ANY
  // grid, whatever the aliasing in the flux samples -- the structural
  // conservation the expanded pointwise form `a lap v + grad a . grad v`
  // cannot have. Only recovered fluxes use the unfiltered stage state.
  // A model with no opting field never reaches this block
  // (flux_ is empty: no buffers, no transforms, byte-identical path).
  if (any_active_flux) {
    Fields J = fluxView();
    if (step_ops_->use_grouped_density) {
      detail::evalAssembledFlux(step_ops_->transport_terms, step_ops_->bulk_laws,
                                stage, derivs_, J, execution());
    } else if (step_ops_->model.has_value()) {
      const auto& dev_model = *step_ops_->model;
      auto eval_flux = [&] {
        if (dev_model.flux == nullptr) {
          throw std::logic_error("CUDA model declares hasFlux but has no device flux hook");
        }
        dev_model.flux(dev_model.parameters.get(), step_ops_->band, derivs_.grad, J);
      };
      if (dev_model.can_fail_locally) {
        cudaGuard("CUDA flux density", eval_flux);
      } else {
        eval_flux();
      }
    } else {
      if (recovered_flux_) {
        recovered_flux_->recoveredFluxDensity(ublView(), derivs_.grad, J);
      } else {
        model_->fluxDensity(ublView(), derivs_, J);
      }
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
        step_ops_->copyFiltered(*work_hat_, *work_hat_, dealias_);
        step_ops_->multiplyIkInplace(c, *work_hat_);
        step_ops_->add(nhat_[a], *work_hat_);
      }
    }
  }

  // Sum the physical flux components before adding the reference split.
  // The linear compensation, unlike the physical flux, must reach every
  // mode of the implicit symbol (including Nyquist); it vanishes at k=0.
  if (exact_linear_ && !step_ops_->use_grouped_density) {
    for (int a = 0; a < nf; ++a) {
      if (caps_[static_cast<std::size_t>(a)].frozen) continue;
      const double coefficient = exact_linear_->exactLinearCoefficient(a);
      if (coefficient != 0.0) {
        step_ops_->accumulateFilteredScaled(uhat_[a], nhat_[a], false, 0.0,
                                            coefficient, false);
      }
    }
  }

  if (model_->hasSource()) {
    detail::StepOpsBase::AbmSourceCache* cache_entry = nullptr;
    if (step_ops_->abm_source_cache.active &&
        step_ops_->abm_source_cache.time == t) {
      cache_entry = &step_ops_->abm_source_cache;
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
        cudaGuard("CUDA source", eval_sources);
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
        step_ops_->copySpectrum(*work_hat_, cache_entry->hat[static_cast<std::size_t>(a)]);
      }
      step_ops_->add(nhat_[a], *work_hat_);
    }
    if (cache_entry != nullptr) {
      cache_entry->populated = true;
    }
  }
}

void StabilizedSemiImplicit::inverseState() {
  const int nf = nFields();
  if (nf == 1) {
    if (!caps_[0].frozen) {
      inverse(uhat_[0], u_[0]);
    }
    return;
  }
  std::vector<const Spectrum*> ins;
  std::vector<Field<double>*> outs;
  ins.reserve(static_cast<std::size_t>(nf));
  outs.reserve(static_cast<std::size_t>(nf));
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    ins.push_back(&uhat_[static_cast<std::size_t>(a)]);
    outs.push_back(&u_[static_cast<std::size_t>(a)]);
  }
  if (ins.empty()) {
    return;
  }
  step_ops_->executed_inverses += ins.size();
  step_ops_->fft.inverseBatchUnchecked(ins, outs);
}

detail::StepOpsBase* StabilizedSemiImplicit::stepOps() noexcept {
  return step_ops_.get();
}

const detail::StepOpsBase* StabilizedSemiImplicit::stepOps() const noexcept {
  return step_ops_.get();
}

namespace detail {

ExecutedTransformCounts executedTransformCounts(
    const StabilizedSemiImplicit& solver) noexcept {
  auto& reg = stepOpsRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  const auto it = reg.entries.find(&solver);
  if (it == reg.entries.end() || it->second == nullptr) {
    return {};
  }
  return ExecutedTransformCounts{it->second->executed_forwards,
                                 it->second->executed_inverses};
}

void resetExecutedTransformCounts(
    const StabilizedSemiImplicit& solver) noexcept {
  auto& reg = stepOpsRegistry();
  std::lock_guard<std::mutex> lock(reg.mutex);
  const auto it = reg.entries.find(&solver);
  if (it == reg.entries.end() || it->second == nullptr) {
    return;
  }
  it->second->executed_forwards = 0;
  it->second->executed_inverses = 0;
}

}  // namespace detail

detail::DeviceStep* StabilizedSemiImplicit::cudaStep() noexcept {
#ifdef ALOUETTE_HAVE_GPU
  return dynamic_cast<detail::DeviceStep*>(step_ops_.get());
#else
  return nullptr;
#endif
}

bool StabilizedSemiImplicit::cudaExecution() const noexcept {
  return step_ops_ != nullptr && step_ops_->residency() == FieldResidency::Device;
}

void StabilizedSemiImplicit::applyUpdate(double h, double) {
  // The stage time is unused by the base rule: the manufactured source was
  // already folded into nhat_ by computeNhat(t). It is in the signature for
  // subclasses whose corrector evaluates the source at the stage END t + h
  // (audit F06). Named parameters live in the header.
  const int nf = nFields();
  for (int a = 0; a < nf; ++a) {
    if (caps_[static_cast<std::size_t>(a)].frozen) {
      continue;
    }
    step_ops_->update(uhat_[a], nhat_[a], Lhat_[a], h, S_[a]);
  }
}

void StabilizedSemiImplicit::ensureLyapunovScratch() const {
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
  if (!step_ops_->has_energy) {
    throw std::logic_error(
        "StabilizedSemiImplicit::lyapunov: model '" + model_->name() +
        "' declares no energy functional (EnergyPolicy::None)");
  }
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
  // the solver's: the default path resolves to exactly Runtime::mpiComm(),
  // while a serial micro handle (MPI_COMM_SELF) reduces over itself and never
  // touches the macro communicator.
  if (!lyap_bulk_ || !lyap_hat_) {
    cudaGuard("CUDA Lyapunov buffers", [&] { ensureLyapunovScratch(); });
  }

  // Reinterpreting because this is the documented void* <-> MPI_Comm boundary
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  double local_bulk = 0.0;
  double local_grad = 0.0;
  if (step_ops_->model.has_value()) {
    const auto& dev_model = *step_ops_->model;
    cudaGuard("CUDA Lyapunov bulk", [&] {
      dev_model.bulk(dev_model.parameters.get(), step_ops_->state, *lyap_bulk_);
      const auto [bulk, finite] = step_ops_->sumFinite(*lyap_bulk_);
      local_bulk = finite ? bulk : std::numeric_limits<double>::quiet_NaN();
    });
    for (int a = 0; a < nFields(); ++a) {
      const auto kappa = dev_model.kappa[a];
      if (kappa == 0.0) continue;
      forward(u_[a], *lyap_hat_);
      local_grad += step_ops_->gradientSum(grid_, *lyap_hat_, kappa);
    }
  } else {
    const auto evaluate_bulk = [&] {
      model_->bulkDensity(step_ops_->state, *lyap_bulk_);
      const auto [bulk, finite] = step_ops_->sumFinite(*lyap_bulk_);
      local_bulk = finite ? bulk : std::numeric_limits<double>::quiet_NaN();
    };
    if (step_ops_->distributed_gp) {
      core::collectiveGuard(mpi_comm_, "GP Lyapunov bulk", evaluate_bulk);
    } else {
      evaluate_bulk();
    }
    for (int a = 0; a < nFields(); ++a) {
      const double kappa = model_->gradientCoeff(a);
      if (kappa == 0.0) continue;
      forward(u_[a], *lyap_hat_);
      local_grad += step_ops_->gradientSum(grid_, *lyap_hat_, kappa);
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

StateDiagnostics StabilizedSemiImplicit::stateDiagnostics(int a) const {
  double sum = 0.0;
  bool finite = true;
  bool ok = true;
  std::string message;
  try {
    const auto& state = field(a);
    const auto local = step_ops_->sumFinite(state);
    sum = local.first;
    finite = local.second;
  } catch (const std::exception& error) {
    ok = false;
    message = std::string("state diagnostics: ") + error.what();
  }
  const double local[] = {ok ? sum : 0.0, finite ? 0.0 : 1.0, ok ? 0.0 : 1.0};
  double global[3]{};
  // Sanctioned opaque MPI boundary, consistent with lyapunov().
  MPI_Allreduce(local, global, 3, MPI_DOUBLE, MPI_SUM, core::toMpiComm(mpi_comm_));
  if (global[2] != 0.0) {
    throw std::runtime_error(core::collectiveFailure(ok, message, mpi_comm_));
  }
  finite = global[1] == 0.0;
  return {finite ? global[0] * (grid_.dx * grid_.dy * grid_.dz)
                 : std::numeric_limits<double>::quiet_NaN(), finite};
}

FftKind StabilizedSemiImplicit::fftKind() const noexcept {
  return step_ops_->hermitian ? FftKind::R2C : FftKind::C2C;
}

void StabilizedSemiImplicit::ensureSpectralOperators() const {
  if (spectral_operators_) return;
  if (execution() != ExecutionKind::Host) {
    throw std::logic_error(
        "StabilizedSemiImplicit::spectralOperators: Host execution is required");
  }
  spectral_operators_ = std::make_unique<SpectralOperators>(
      step_ops_->fft, std::array<double, 3>{grid_.Lx, grid_.Ly, grid_.Lz});
}

SpectralOperators& StabilizedSemiImplicit::spectralOperators() {
  ensureSpectralOperators();
  return *spectral_operators_;
}

const SpectralOperators& StabilizedSemiImplicit::spectralOperators() const {
  ensureSpectralOperators();
  return *spectral_operators_;
}

std::vector<Field<double>> StabilizedSemiImplicit::stageHostState() const {
  std::vector<Field<double>> staging;
  core::collectiveGuard(mpi_comm_, "checkpoint write buffers", [&] {
    staging.reserve(u_.size());
    for (std::size_t a = 0; a < u_.size(); ++a) {
      const auto name = "u" + std::to_string(a);
      step_ops_->checkRestartField(u_[a]);
      staging.emplace_back(name, lnx(), lny(), lnz());
      staging.back().copyFrom(u_[a]);
    }
  });
  return staging;
}

void StabilizedSemiImplicit::checkRestartTarget() const {
  core::collectiveGuard(mpi_comm_, "checkpoint read buffers", [&] {
    for (const auto& f : u_) {
      step_ops_->checkRestartField(f);
    }
  });
}

void StabilizedSemiImplicit::restoreHostState(
    const std::vector<Field<double>>& host_fields, double time,
    const std::string& path, const CheckpointInfo& info,
    const CheckpointRestartOptions& options) {
  core::collectiveGuard(mpi_comm_, "restoreHostState preflight", [&] {
    if (!std::isfinite(time)) {
      throw std::invalid_argument("restoreHostState: nonfinite restart time");
    }
    if (host_fields.size() != u_.size()) {
      throw std::invalid_argument(
          "restoreHostState: field count does not match solver");
    }
    for (std::size_t a = 0; a < u_.size(); ++a) {
      if (host_fields[a].residency() != FieldResidency::Host) {
        throw std::invalid_argument(
            "restoreHostState: staged fields must be Host-resident");
      }
      if (host_fields[a].shape3() != u_[a].shape3()) {
        throw std::invalid_argument(
            "restoreHostState: staged field shape does not match solver");
      }
      const auto& f = host_fields[a];
      if (!std::all_of(f.data(), f.data() + f.size(),
                       [](double x) { return std::isfinite(x); })) {
        throw std::runtime_error(cudaExecution() ? "readCheckpoint: nonfinite CUDA restart payload"
                                                 : "readCheckpoint: nonfinite Host restart payload");
      }
    }
  });
  if (cudaExecution()) {
    // Validation, device allocations, uploads, and all metadata allocations
    // must finish before publishing any state. The Device stage caches references
    // to these Field handles; keep their addresses stable.
    std::vector<Field<double>> candidates;
    CheckpointInfo recorded;
    std::string recorded_path;
    cudaGuard("CUDA restart candidates", [&] {
      candidates.reserve(u_.size());
      for (std::size_t a = 0; a < u_.size(); ++a) {
        candidates.emplace_back("u_" + std::to_string(a), lnx(), lny(), lnz(),
                                FieldResidency::Device);
        candidates.back().copyFrom(host_fields[a]);
      }
      recorded = info;
      recorded_path = path;
    });
    static_assert(std::is_nothrow_swappable_v<Field<double>>);
    static_assert(std::is_nothrow_move_assignable_v<CheckpointInfo>);
    for (std::size_t a = 0; a < u_.size(); ++a) std::swap(u_[a], candidates[a]);
    time_ = time;
    resetCheckpointHistory();
    restart_info_ = std::move(recorded);
    restart_options_ = options;
    restart_path_ = std::move(recorded_path);
    return;
  }
  CheckpointInfo recorded;
  std::string recorded_path;
  core::collectiveGuard(mpi_comm_, "restoreHostState metadata", [&] {
    recorded = info;
    recorded_path = path;
  });
  static_assert(std::is_nothrow_move_assignable_v<CheckpointInfo>);
  for (std::size_t a = 0; a < u_.size(); ++a) {
    u_[a].copyFrom(host_fields[a]);
  }
  time_ = time;
  resetCheckpointHistory();
  restart_info_ = std::move(recorded);
  restart_options_ = options;
  restart_path_ = std::move(recorded_path);
}

void StabilizedSemiImplicit::saveCheckpoint(const std::string& path) const {
  saveSolverCheckpoint(*this, path);
}

void StabilizedSemiImplicit::loadCheckpoint(const std::string& path) {
  loadSolverCheckpoint(*this, path, CheckpointRestartOptions{});
}

IntegrationMetadata StabilizedSemiImplicit::integrationMetadata() const {
  IntegrationMetadata data;
  data.version = IntegrationMetadata::kCurrentVersion;
  data.scheme = "stabilized_semi_implicit";
  data.filter = dealias_ ? "legacy_two_thirds_v1" : "none";
  data.dt = dt_;
  data.substeps = substeps_;
  data.history = "not_required";
  return data;
}

void StabilizedSemiImplicit::resetCheckpointHistory() noexcept {}

CheckpointHistoryPayload StabilizedSemiImplicit::stageCheckpointHistory() const {
  return {};
}

void StabilizedSemiImplicit::restoreCheckpointHistory(
    const CheckpointHistoryPayload& /*payload*/) {}

CheckpointInfo StabilizedSemiImplicit::loadCheckpoint(
    const std::string& path, const CheckpointRestartOptions& options) {
  return loadSolverCheckpoint(*this, path, options);
}

std::string StabilizedSemiImplicit::runManifest(
    const std::string& driver_json) const {
  return buildRunManifest(*this, driver_json);
}

void StabilizedSemiImplicit::writeRunManifest(
    const std::string& path, const std::string& driver_json) const {
  alouette::writeRunManifest(*this, path, driver_json);
}

}  // namespace alouette
