// SPDX-License-Identifier: BSD-3-Clause
// Copyright 2026 Tommaso Barani
/**
 * \file MechanicsCell.cxx
 * \brief The M5 steady tensor cell solver: the implementation.
 * \author Tommaso Barani
 */
#include "alouette/homogenization/mechanics/MechanicsCell.h"

// IsotropicLaw.h is not pulled in by the frozen MechanicsCell.h (its member is
// the LocalLaw base); the (lambda, mu) constructor owns the built-in law, so
// the concrete header is included here.
#include "alouette/homogenization/mechanics/IsotropicLaw.h"

#include "alouette/core/CellSupport.h"
#include "alouette/core/Collective.h"
#include "alouette/core/FlexibleGmres.h"
#include "../../core/DeviceFlexibleGmres.h"
#include "../CellFft.h"
#include "../../core/ExecSpace.h"
#include "../../core/FieldAccess.h"
#include "../../core/FieldOps.h"
#include "../../core/MpiComm.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {
namespace homogenization {
namespace mechanics {

namespace {

/// The AA(m) history depth: M4's D7 default, inherited (five residual pairs
/// is the design default for the shared accelerator).
constexpr int kAndersonM = 5;

/// A01 (the 2026-11-09 audit): the monitor is evaluated BEFORE the
/// projection (`applyOperatorWithEMode()`), so the iterate at `it == 0`
/// is the CALLER's seed. A seed can be divergence-free yet carry a wrong mean
/// or a curl-incompatible mode: `eta <= eta_tol` alone is then not
/// sufficient. The convergence exit is therefore permitted only from the
/// first PROJECTED iterate. A genuinely converged seed costs one extra
/// iteration; the converged answer is unchanged.
constexpr int kFirstProjectedIteration = 1;

/// The number of normal (diagonal) components, in TFEL order (xx, yy, zz).
constexpr int kNormalComponents = 3;

/// The 6x6 per-voxel tangent entry count, row-major `K[a*6+b]` (the D13
/// Newton driver's tangent layout, LocalLaw.h).
constexpr int kTangentComponents = kSymComponents * kSymComponents;

/// `sigma_ij = lambda eps_mm delta_ij + 2 mu eps_ij`: the stored shear
/// components are TRUE tensor components, so the stored stiffness' shear
/// diagonal reads `2 mu`, never `mu` (measured against MFront/MGIS; design
/// note section 3(g)-iii: `K[0] = lambda + 2 mu`, `K[1] = lambda`,
/// `K[21] = 2 mu`). The same factor the GreenOperator's reference
/// compliance is built with, so C0 and K share one convention by
/// construction.
constexpr double kIsotropicShearFactor = 2.0;

/// Map field residency to its matching Kokkos execution kind.
ExecutionKind execOf(FieldResidency residency) noexcept {
  return residency == FieldResidency::Device ? ExecutionKind::Device
                                             : ExecutionKind::Host;
}

void forwardSix(detail::CellFft& fft, const std::vector<Field<double>>& ins,
                std::vector<Field<std::complex<double>>>& outs) {
  std::array<const Field<double>*, kSymComponents> in_ptrs{};
  std::array<Field<std::complex<double>>*, kSymComponents> out_ptrs{};
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    in_ptrs[idx] = &ins[idx];
    out_ptrs[idx] = &outs[idx];
  }
  fft.forwardBatch(in_ptrs, out_ptrs);
}

void inverseSix(detail::CellFft& fft,
                const std::vector<Field<std::complex<double>>>& ins,
                std::vector<Field<double>>& outs) {
  std::array<const Field<std::complex<double>>*, kSymComponents> in_ptrs{};
  std::array<Field<double>*, kSymComponents> out_ptrs{};
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    in_ptrs[idx] = &ins[idx];
    out_ptrs[idx] = &outs[idx];
  }
  fft.inverseBatch(in_ptrs, out_ptrs);
}

template <class Exec>
struct ElasticPolarization {
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> strain;
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> stress;
  Kokkos::Array<detail::RealView<Exec>, kSymComponents> dst;
  double lambda;
  double two_mu;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    const double trace = strain[0](i) + strain[1](i) + strain[2](i);
    for (int a = 0; a < kSymComponents; ++a) {
      const double dnorm = (a < kNormalComponents) ? 1.0 : 0.0;
      dst[a](i) = stress[a](i) - (lambda * trace * dnorm + two_mu * strain[a](i));
    }
  }
};

template <class Exec, int N>
struct FieldSums {
  using value_type = double[];
  int value_count = N;
  Kokkos::Array<detail::ConstRealView<Exec>, N> fields;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, double* out) const {
    for (int a = 0; a < N; ++a) out[a] += fields[a](i);
  }
};

template <class Exec>
struct FieldDiff {
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> g;
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> x;
  Kokkos::Array<detail::RealView<Exec>, kSymComponents> f;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    for (int a = 0; a < kSymComponents; ++a) {
      f[a](i) = g[a](i) - x[a](i);
    }
  }
};

template <class Exec>
struct ApplyTangent {
  Kokkos::Array<detail::ConstRealView<Exec>, kTangentComponents> k_views;
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> v;
  Kokkos::Array<detail::RealView<Exec>, kSymComponents> d_sigma;
  Kokkos::Array<detail::RealView<Exec>, kSymComponents> d_tau;
  double lambda0;
  double two_mu0;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    double v_loc[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) v_loc[a] = v[a](i);
    const double tr_v = v_loc[0] + v_loc[1] + v_loc[2];
    for (int a = 0; a < kSymComponents; ++a) {
      double ds = 0.0;
      for (int b = 0; b < kSymComponents; ++b) {
        ds += k_views[a * kSymComponents + b](i) * v_loc[b];
      }
      d_sigma[a](i) = ds;
      const double c0v = lambda0 * (a < kNormalComponents ? tr_v : 0.0) +
                         two_mu0 * v_loc[a];
      d_tau[a](i) = ds - c0v;
    }
  }
};

template <class Exec>
struct UnpackSix {
  detail::ConstRealView<Exec> packed;
  Kokkos::Array<detail::RealView<Exec>, kSymComponents> dst;
  std::size_t n_voxels;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    for (int a = 0; a < kSymComponents; ++a) {
      dst[a](i) = packed(static_cast<std::size_t>(a) * n_voxels + i);
    }
  }
};

template <class Exec>
struct DiffShiftPack {
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> lhs;
  Kokkos::Array<detail::ConstRealView<Exec>, kSymComponents> rhs;
  Kokkos::Array<double, kSymComponents> shift;
  detail::RealView<Exec> packed;
  std::size_t n_voxels;
  double sign;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t i) const {
    for (int a = 0; a < kSymComponents; ++a) {
      const double val = lhs[a](i) - rhs[a](i) + shift[a];
      packed(static_cast<std::size_t>(a) * n_voxels + i) = sign * val;
    }
  }
};

template <class Exec>
std::array<double, 2> resolveReferenceImpl(const Field<double>& voxels,
                                             void* mpi_comm) {
  std::array<double, 2> local_extremes{
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};
  std::string local_error;
  try {
    detail::FieldAccess::check<Exec>(voxels);
    const std::size_t n = voxels.size();
    if (n > 0) {
      const detail::ConstRealView<Exec> src =
          detail::FieldAccess::view<Exec>(voxels, true);
      using MinMax = Kokkos::MinMax<double>;
      typename MinMax::value_type result{};
      const Exec exec;
      Kokkos::parallel_reduce(
          "MechanicsCell::resolveReference",
          detail::RangePolicy<Exec>(exec, 0, n),
          KOKKOS_LAMBDA(std::size_t i, typename MinMax::value_type& r) {
            const double v = src(i);
            if (v < r.min_val) r.min_val = v;
            if (v > r.max_val) r.max_val = v;
          },
          MinMax(result));
      local_extremes[0] = result.min_val;
      local_extremes[1] = result.max_val;
    }
  } catch (const std::exception& error) {
    local_error = std::string("MechanicsCell: ") + error.what();
  }
  const std::string failure =
      core::collectiveFailure(local_error.empty(), local_error, mpi_comm);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
  std::array<double, 2> extremes{};
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  MPI_Allreduce(&local_extremes[0], &extremes[0], 1, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(&local_extremes[1], &extremes[1], 1, MPI_DOUBLE, MPI_MAX, comm);
  return extremes;
}

template <class Exec>
void assembleTauImpl(double lambda0, double mu0,
                       const std::vector<Field<double>>& eps,
                       const std::vector<Field<double>>& sigma,
                       std::vector<Field<double>>& tau) {
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(eps[idx]);
    detail::FieldAccess::check<Exec>(sigma[idx]);
    detail::FieldAccess::check<Exec>(tau[idx]);
  }
  const std::size_t n = tau[0].size();
  if (n == 0) {
    for (auto& field : tau) {
      detail::FieldAccess::markWritten<Exec>(field);
    }
    return;
  }
  if constexpr (!detail::is_device_exec_v<Exec>) {
    // Preserve the per-component Host loop structure so floating-point
    // contraction/rounding matches the pinned high-contrast AA(5) trajectory.
    const detail::ConstRealView<Exec> e0 = detail::FieldAccess::view<Exec>(eps[0], true);
    const detail::ConstRealView<Exec> e1 = detail::FieldAccess::view<Exec>(eps[1], true);
    const detail::ConstRealView<Exec> e2 = detail::FieldAccess::view<Exec>(eps[2], true);
    const Exec exec;
    for (int a = 0; a < kSymComponents; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      const detail::ConstRealView<Exec> ea = detail::FieldAccess::view<Exec>(eps[idx], true);
      const detail::ConstRealView<Exec> sa = detail::FieldAccess::view<Exec>(sigma[idx], true);
      const detail::RealView<Exec> ta = detail::FieldAccess::view<Exec>(tau[idx], false);
      const double dnorm = (a < kNormalComponents) ? 1.0 : 0.0;
      Kokkos::parallel_for(
          "MechanicsCell::assemble_tau_comp",
          detail::RangePolicy<Exec>(exec, 0, n),
          [=](std::size_t i) {
            const double tr = e0(i) + e1(i) + e2(i);
            ta(i) = sa(i) - (lambda0 * tr * dnorm + 2.0 * mu0 * ea(i));
          });
    }
    return;
  }
  ElasticPolarization<Exec> op{{}, {}, {}, lambda0, kIsotropicShearFactor * mu0};
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    op.strain[a] = detail::FieldAccess::view<Exec>(eps[idx], true);
    op.stress[a] = detail::FieldAccess::view<Exec>(sigma[idx], true);
    op.dst[a] = detail::FieldAccess::view<Exec>(tau[idx], false);
  }
  const Exec exec;
  Kokkos::parallel_for("MechanicsCell::assemble_tau",
                       detail::RangePolicy<Exec>(exec, 0, n), op);
  for (auto& field : tau) {
    detail::FieldAccess::markWritten<Exec>(field);
  }
}

template <class Exec, int N>
void sumFieldsImpl(const std::vector<Field<double>>& fields_a,
                     const std::vector<Field<double>>* fields_b,
                     double out[N]) {
  static_assert(N == kSymComponents || N == 2 * kSymComponents);
  for (int a = 0; a < N; ++a) {
    out[a] = 0.0;
  }
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(fields_a[idx]);
    if (fields_b != nullptr) {
      detail::FieldAccess::check<Exec>((*fields_b)[idx]);
    }
  }
  const std::size_t n = fields_a[0].size();
  if (n == 0) {
    return;
  }
  FieldSums<Exec, N> sum_op{};
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    sum_op.fields[a] = detail::FieldAccess::view<Exec>(fields_a[idx], true);
    if constexpr (N == 2 * kSymComponents) {
      sum_op.fields[kSymComponents + a] =
          detail::FieldAccess::view<Exec>((*fields_b)[idx], true);
    }
  }
  Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> output(out, N);
  const Exec exec;
  Kokkos::parallel_reduce("MechanicsCell::sum_fields",
                          detail::RangePolicy<Exec>(exec, 0, n), sum_op, output);
}

template <class Exec>
void computeFpResidualImpl(const std::vector<Field<double>>& g_eps,
                              const std::vector<Field<double>>& eps,
                              std::vector<Field<double>>& fp_residual) {
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(g_eps[idx]);
    detail::FieldAccess::check<Exec>(eps[idx]);
    detail::FieldAccess::check<Exec>(fp_residual[idx]);
  }
  const std::size_t n = fp_residual[0].size();
  if (n == 0) {
    for (auto& f : fp_residual) {
      detail::FieldAccess::markWritten<Exec>(f);
    }
    return;
  }
  FieldDiff<Exec> op{};
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    op.g[a] = detail::FieldAccess::view<Exec>(g_eps[idx], true);
    op.x[a] = detail::FieldAccess::view<Exec>(eps[idx], true);
    op.f[a] = detail::FieldAccess::view<Exec>(fp_residual[idx], false);
  }
  const Exec exec;
  Kokkos::parallel_for("MechanicsCell::fp_residual",
                       detail::RangePolicy<Exec>(exec, 0, n), op);
  for (auto& f : fp_residual) {
    detail::FieldAccess::markWritten<Exec>(f);
  }
}

template <class Exec>
void packDiffShiftImpl(const std::vector<Field<double>>& lhs,
                          const std::vector<Field<double>>& rhs,
                          const std::array<double, kSymComponents>& shift,
                          Field<double>& packed, std::size_t n_voxels,
                          double sign) {
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(lhs[idx]);
    detail::FieldAccess::check<Exec>(rhs[idx]);
  }
  detail::FieldAccess::check<Exec>(packed);
  if (n_voxels == 0) {
    detail::FieldAccess::markWritten<Exec>(packed);
    return;
  }
  DiffShiftPack<Exec> op{{}, {}, {}, detail::FieldAccess::view<Exec>(packed, false),
                         n_voxels, sign};
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    op.lhs[a] = detail::FieldAccess::view<Exec>(lhs[idx], true);
    op.rhs[a] = detail::FieldAccess::view<Exec>(rhs[idx], true);
    op.shift[a] = shift[idx];
  }
  const Exec exec;
  Kokkos::parallel_for("MechanicsCell::diff_shift_pack",
                       detail::RangePolicy<Exec>(exec, 0, n_voxels), op);
  detail::FieldAccess::markWritten<Exec>(packed);
}

template <class Exec>
void unpackSixImpl(const Field<double>& packed,
                     std::vector<Field<double>>& dst, std::size_t n_voxels) {
  detail::FieldAccess::check<Exec>(packed);
  for (int a = 0; a < kSymComponents; ++a) {
    detail::FieldAccess::check<Exec>(dst[static_cast<std::size_t>(a)]);
  }
  if (n_voxels == 0) {
    for (auto& f : dst) {
      detail::FieldAccess::markWritten<Exec>(f);
    }
    return;
  }
  UnpackSix<Exec> op{detail::FieldAccess::view<Exec>(packed, true), {}, n_voxels};
  for (int a = 0; a < kSymComponents; ++a) {
    op.dst[a] = detail::FieldAccess::view<Exec>(dst[static_cast<std::size_t>(a)], false);
  }
  const Exec exec;
  Kokkos::parallel_for("MechanicsCell::unpack_six",
                       detail::RangePolicy<Exec>(exec, 0, n_voxels), op);
  for (auto& f : dst) {
    detail::FieldAccess::markWritten<Exec>(f);
  }
}

template <class Exec>
void applyTangentImpl(const std::vector<Field<double>>& tangent,
                        const std::vector<Field<double>>& v_comp,
                        std::vector<Field<double>>& d_sigma,
                        std::vector<Field<double>>& d_tau, double lambda0,
                        double mu0, std::size_t n_voxels) {
  for (int c = 0; c < kTangentComponents; ++c) {
    detail::FieldAccess::check<Exec>(tangent[static_cast<std::size_t>(c)]);
  }
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    detail::FieldAccess::check<Exec>(v_comp[idx]);
    detail::FieldAccess::check<Exec>(d_sigma[idx]);
    detail::FieldAccess::check<Exec>(d_tau[idx]);
  }
  if (n_voxels == 0) {
    for (auto& f : d_sigma) detail::FieldAccess::markWritten<Exec>(f);
    for (auto& f : d_tau) detail::FieldAccess::markWritten<Exec>(f);
    return;
  }
  ApplyTangent<Exec> op{{}, {}, {}, {}, lambda0, kIsotropicShearFactor * mu0};
  for (int c = 0; c < kTangentComponents; ++c) {
    op.k_views[c] = detail::FieldAccess::view<Exec>(
        tangent[static_cast<std::size_t>(c)], true);
  }
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    op.v[a] = detail::FieldAccess::view<Exec>(v_comp[idx], true);
    op.d_sigma[a] = detail::FieldAccess::view<Exec>(d_sigma[idx], false);
    op.d_tau[a] = detail::FieldAccess::view<Exec>(d_tau[idx], false);
  }
  const Exec exec;
  Kokkos::parallel_for("MechanicsCell::apply_tangent",
                       detail::RangePolicy<Exec>(exec, 0, n_voxels), op);
  for (auto& f : d_sigma) detail::FieldAccess::markWritten<Exec>(f);
  for (auto& f : d_tau) detail::FieldAccess::markWritten<Exec>(f);
}

struct NkWorkspace {
  std::vector<Field<double>> trial;
  std::vector<Field<double>> sigma_tmp;
  std::vector<Field<double>> tau_tmp;
  std::vector<Field<double>> g_tmp;
  std::vector<Field<std::complex<double>>> tau_hat_tmp;
  std::vector<Field<std::complex<double>>> corr_hat_tmp;
  std::unique_ptr<Field<double>> rhs_pack;
  std::unique_ptr<Field<double>> delta_pack;
  std::vector<Field<double>> v_comp;
  std::vector<Field<double>> d_sigma;
  std::unique_ptr<detail::FieldFlexibleGmresBase> gmres;
};

template <class Exec, class ApplyFn>
void runFgmres(const ApplyFn& apply_j, const Field<double>& rhs_pack,
                Field<double>& delta_pack, const std::array<int, 3>& packed_shape,
                void* mpi_comm, const core::FlexibleGmresParams& params,
                NkWorkspace& ws) {
  if (!ws.gmres) {
    ws.gmres = std::make_unique<detail::FieldFlexibleGmres<Exec>>(
        packed_shape, std::min(params.restart, params.max_iter), mpi_comm);
  }
  const auto precond = [](const Field<double>& in, Field<double>& out) {
    out.copyFrom(in);
  };
  ws.gmres->solve(apply_j, precond, rhs_pack, delta_pack, params);
}

std::unique_ptr<NkWorkspace> makeNkWorkspace(int nx, int ny, int nz,
                                               int sx, int sy, int sz,
                                               FieldResidency residency) {
  auto ws = std::make_unique<NkWorkspace>();
  ws->trial.reserve(kSymComponents);
  ws->sigma_tmp.reserve(kSymComponents);
  ws->tau_tmp.reserve(kSymComponents);
  ws->g_tmp.reserve(kSymComponents);
  ws->tau_hat_tmp.reserve(kSymComponents);
  ws->corr_hat_tmp.reserve(kSymComponents);
  ws->v_comp.reserve(kSymComponents);
  ws->d_sigma.reserve(kSymComponents);
  for (int a = 0; a < kSymComponents; ++a) {
    const std::string tag = std::to_string(a);
    ws->trial.emplace_back("nk_trial_" + tag, nx, ny, nz, residency);
    ws->sigma_tmp.emplace_back("nk_sigma_" + tag, nx, ny, nz, residency);
    ws->tau_tmp.emplace_back("nk_tau_" + tag, nx, ny, nz, residency);
    ws->g_tmp.emplace_back("nk_g_" + tag, nx, ny, nz, residency);
    ws->tau_hat_tmp.emplace_back("nk_tau_hat_" + tag, sx, sy, sz, residency);
    ws->corr_hat_tmp.emplace_back("nk_corr_hat_" + tag, sx, sy, sz, residency);
    ws->v_comp.emplace_back("nk_v_" + tag, nx, ny, nz, residency);
    ws->d_sigma.emplace_back("nk_dsig_" + tag, nx, ny, nz, residency);
  }
  ws->rhs_pack = std::make_unique<Field<double>>(
      "nk_pack", kSymComponents * nx, ny, nz, residency);
  ws->delta_pack = std::make_unique<Field<double>>(
      "nk_delta", kSymComponents * nx, ny, nz, residency);
  return ws;
}

void computeResidualShifts(const MacroLoad& load, double mu0,
                             const double x_mean[kSymComponents],
                             const double sig_mean[kSymComponents],
                             const double g_mean[kSymComponents],
                             std::array<double, kSymComponents>& shift) {
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    if (load.bc[idx] == ComponentBC::Strain) {
      shift[idx] = -load.target[idx] + g_mean[a];
    } else {
      shift[idx] = -x_mean[a] + g_mean[a] +
                   (sig_mean[a] - load.target[idx]) /
                       (kIsotropicShearFactor * mu0);
    }
  }
}

template <class Exec>
void solveNewtonKrylovImpl(
    void* mpi_comm, double lambda0, double mu0, const MacroLoad& load,
    LocalLaw& law, detail::CellFft& fft, const GreenOperator& green_op,
    const NewtonOptions& opts, double ntot, int nx, int ny, int nz,
    std::size_t n_voxels, const double mean_eps[kSymComponents],
    const double mean_sig[kSymComponents],
    const std::vector<Field<double>>& tangent, std::vector<Field<double>>& eps,
    const std::vector<Field<std::complex<double>>>& tau_hat,
    std::vector<Field<std::complex<double>>>& eps_hat, NkWorkspace& ws) {
  MPI_Comm comm = core::toMpiComm(mpi_comm);

  // 1. Assemble F_cur into rhs_pack (as -F_cur) using tau_hat already computed.
  green_op.applyOperator(tau_hat, ws.corr_hat_tmp);
  inverseSix(fft, ws.corr_hat_tmp, ws.g_tmp);
  double g_sum[kSymComponents]{};
  sumFieldsImpl<Exec, kSymComponents>(ws.g_tmp, nullptr, g_sum);
  MPI_Allreduce(MPI_IN_PLACE, g_sum, kSymComponents, MPI_DOUBLE, MPI_SUM, comm);
  double g_mean[kSymComponents];
  for (int a = 0; a < kSymComponents; ++a) g_mean[a] = g_sum[a] / ntot;

  std::array<double, kSymComponents> shift{};
  computeResidualShifts(load, mu0, mean_eps, mean_sig, g_mean, shift);
  packDiffShiftImpl<Exec>(eps, ws.g_tmp, shift, *ws.rhs_pack, n_voxels,
                             -1.0);

  const double norm_F_sq_local = detail::FieldOps::sumSquares(*ws.rhs_pack);
  double eps_norm_sq_local = 0.0;
  for (int a = 0; a < kSymComponents; ++a) {
    eps_norm_sq_local +=
        detail::FieldOps::sumSquares(eps[static_cast<std::size_t>(a)]);
  }
  double norm_pair[2] = {norm_F_sq_local, eps_norm_sq_local};
  MPI_Allreduce(MPI_IN_PLACE, norm_pair, 2, MPI_DOUBLE, MPI_SUM, comm);
  const double norm_F = std::sqrt(norm_pair[0]);
  const double eps_norm = std::sqrt(norm_pair[1]);

  // 2. Jacobian action on packed field.
  const auto apply_J = [&](const Field<double>& v_pack,
                           Field<double>& w_pack) {
    unpackSixImpl<Exec>(v_pack, ws.v_comp, n_voxels);
    applyTangentImpl<Exec>(tangent, ws.v_comp, ws.d_sigma, ws.tau_tmp,
                             lambda0, mu0, n_voxels);

    double vd_sums[2 * kSymComponents]{};
    sumFieldsImpl<Exec, 2 * kSymComponents>(ws.v_comp, &ws.d_sigma, vd_sums);
    MPI_Allreduce(MPI_IN_PLACE, vd_sums, 2 * kSymComponents, MPI_DOUBLE,
                  MPI_SUM, comm);

    forwardSix(fft, ws.tau_tmp, ws.tau_hat_tmp);
    green_op.applyOperator(ws.tau_hat_tmp, ws.corr_hat_tmp);
    inverseSix(fft, ws.corr_hat_tmp, ws.g_tmp);

    double jg_sum[kSymComponents]{};
    sumFieldsImpl<Exec, kSymComponents>(ws.g_tmp, nullptr, jg_sum);
    MPI_Allreduce(MPI_IN_PLACE, jg_sum, kSymComponents, MPI_DOUBLE, MPI_SUM,
                  comm);

    std::array<double, kSymComponents> j_shift{};
    for (int a = 0; a < kSymComponents; ++a) {
      const double v_mean = vd_sums[a] / ntot;
      const double dsig_mean = vd_sums[kSymComponents + a] / ntot;
      const double g_m = jg_sum[a] / ntot;
      const double target_m =
          (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain)
              ? v_mean
              : dsig_mean / (kIsotropicShearFactor * mu0);
      j_shift[static_cast<std::size_t>(a)] = target_m - (v_mean - g_m);
    }
    packDiffShiftImpl<Exec>(ws.v_comp, ws.g_tmp, j_shift, w_pack, n_voxels,
                               1.0);
  };

  const core::FlexibleGmresParams fgmres_params{
      opts.krylov_restart, opts.krylov_max_iter, opts.krylov_rtol, false};
  runFgmres<Exec>(apply_J, *ws.rhs_pack, *ws.delta_pack,
                   std::array<int, 3>{kSymComponents * nx, ny, nz}, mpi_comm,
                   fgmres_params, ws);
  unpackSixImpl<Exec>(*ws.delta_pack, ws.v_comp, n_voxels);

  // 3. Armijo backtracking line search (or full step).
  if (!opts.use_line_search) {
    for (int a = 0; a < kSymComponents; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      detail::FieldOps::axpy(eps[idx], 1.0, ws.v_comp[idx]);
    }
  } else {
    double alpha = 1.0;
    bool accepted = false;
    for (int bt = 0; bt <= opts.max_backtracks; ++bt) {
      for (int a = 0; a < kSymComponents; ++a) {
        const auto idx = static_cast<std::size_t>(a);
        ws.trial[idx].copyFrom(eps[idx]);
        detail::FieldOps::axpy(ws.trial[idx], alpha, ws.v_comp[idx]);
      }
      core::collectiveGuard(mpi_comm, "MechanicsCell::solveNewton",
                             [&] { law.stress(ws.trial, ws.sigma_tmp); });
      assembleTauImpl<Exec>(lambda0, mu0, ws.trial, ws.sigma_tmp, ws.tau_tmp);
      forwardSix(fft, ws.tau_tmp, ws.tau_hat_tmp);
      green_op.applyOperator(ws.tau_hat_tmp, ws.corr_hat_tmp);
      inverseSix(fft, ws.corr_hat_tmp, ws.g_tmp);
      double tr_sums[3 * kSymComponents]{};
      sumFieldsImpl<Exec, 2 * kSymComponents>(ws.trial, &ws.sigma_tmp,
                                                tr_sums);
      sumFieldsImpl<Exec, kSymComponents>(ws.g_tmp, nullptr,
                                            tr_sums + 2 * kSymComponents);
      MPI_Allreduce(MPI_IN_PLACE, tr_sums, 3 * kSymComponents, MPI_DOUBLE,
                    MPI_SUM, comm);

      double x_m[kSymComponents], s_m[kSymComponents], gm[kSymComponents];
      for (int a = 0; a < kSymComponents; ++a) {
        x_m[a] = tr_sums[a] / ntot;
        s_m[a] = tr_sums[kSymComponents + a] / ntot;
        gm[a] = tr_sums[2 * kSymComponents + a] / ntot;
      }
      std::array<double, kSymComponents> tr_shift{};
      computeResidualShifts(load, mu0, x_m, s_m, gm, tr_shift);
      packDiffShiftImpl<Exec>(ws.trial, ws.g_tmp, tr_shift, *ws.rhs_pack,
                                 n_voxels, 1.0);
      const double local_r2 = detail::FieldOps::sumSquares(*ws.rhs_pack);
      double global_r2 = 0.0;
      MPI_Allreduce(&local_r2, &global_r2, 1, MPI_DOUBLE, MPI_SUM, comm);
      const double norm_trial = std::sqrt(global_r2);
      if (norm_trial <= (1.0 - opts.armijo_c1 * alpha) * norm_F) {
        for (int a = 0; a < kSymComponents; ++a) {
          const auto idx = static_cast<std::size_t>(a);
          eps[idx].copyFrom(ws.trial[idx]);
        }
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      if (norm_F <= 1e-13 * std::max(1.0, eps_norm)) {
        for (int a = 0; a < kSymComponents; ++a) {
          const auto idx = static_cast<std::size_t>(a);
          detail::FieldOps::axpy(eps[idx], 1.0, ws.v_comp[idx]);
        }
      } else {
        throw std::runtime_error(
            "MechanicsCell::solveNewton: Armijo line search exhausted");
      }
    }
  }

  forwardSix(fft, eps, eps_hat);
}

/// The v1 Newton driver's tangent-constancy floor (the D13 homogeneous
/// scope). MEASURED: a homogeneous law -- the built-in isotropic law on
/// constant (lambda, mu) fields, or a law with a state-independent tangent
/// -- returns BIT-IDENTICAL tangent values at every voxel, so the global
/// spread is exactly 0.0 (the scratch rehearsal prints it). A spatially
/// heterogeneous law returns spreads of O(contrast) (measured 1.0 at a
/// 2x two-region fixture, i.e. twelve orders above this floor). The floor
/// is the roundoff scale of the solver's O(1) normalized moduli (the h = 1
/// bookkeeping); a non-bit-identical per-voxel computation (same physical
/// value, different arithmetic path) still sits far below it, while a real
/// heterogeneity cannot. A relative floor is the recorded v2 refinement if
/// a real-units law ever needs it.
constexpr double kNewtonTangentSpread = 1e-12;

/// Relative pivot floor of the Newton system's 6x6 Gauss-Jordan solve.
/// The reference split (I + Ghat (K - C0)) must be invertible per mode for
/// a Newton step to exist; like the operator's own kMinRelativePivot this
/// is unreachable for a positive-definite K and a positive reference
/// medium, and it exists so that a pathological configuration refuses
/// LOUDLY instead of returning garbage (the v1 policy: never a silent use
/// of an approximate inverse).
constexpr double kNewtonMinRelativePivot = 1e-12;

/**
 * \brief The stored 6x6 reference stiffness `C0` in the TFEL TRUE-shear
 *        convention (the same matrix GreenOperator::referenceCompliance
 *        builds: the normal block lambda0 / lambda0 + 2 mu0, the shear
 *        diagonal 2 mu0).
 *
 * \param lambda0 The reference first Lamé coefficient.
 * \param mu0     The reference shear modulus.
 * \param c0      OUT: 36 entries, row-major `C0[a*6+b]`.
 */
void buildReferenceStiffness(double lambda0, double mu0, double c0[36]) {
  for (int r = 0; r < kSymComponents; ++r) {
    for (int c = 0; c < kSymComponents; ++c) {
      double value = 0.0;
      if (r < kNormalComponents && c < kNormalComponents) {
        value = (r == c) ? lambda0 + kIsotropicShearFactor * mu0 : lambda0;
      } else if (r >= kNormalComponents && r == c) {
        value = kIsotropicShearFactor * mu0;
      }
      c0[kSymComponents * r + c] = value;
    }
  }
}

  // Reference-stiffness assembly lives below; the polarisation kernel is
  // unified across Host and Device in assembleTauImpl<Exec>().

/**
 * \brief Solve the per-mode 6x6 complex Newton system `M x = rhs` by
 *        Gauss-Jordan elimination with partial pivoting (no LAPACK: a
 *        6x6 system is a few hundred flops, and the operator's own
 *        per-mode inverse is hand-rolled the same way).
 *
 * \param m   The 6x6 matrix, row-major `M[a*6+b]`.
 * \param rhs The right-hand side, 6 entries.
 * \param x   OUT: the solution, 6 entries.
 * \throws std::runtime_error If the pivot is negligible relative to the
 *         largest matrix entry (a singular Newton system: the reference
 *         split cannot be inverted at that mode).
 */
void solveDense6x6(const std::complex<double> m[36],
                     const std::complex<double> rhs[6],
                     std::complex<double> x[6]) {
  std::complex<double> a[6][12];
  double scale = 0.0;
  for (int r = 0; r < kSymComponents; ++r) {
    for (int c = 0; c < kSymComponents; ++c) {
      a[r][c] = m[kSymComponents * r + c];
      a[r][kSymComponents + c] = (r == c) ? std::complex<double>(1.0, 0.0)
                                          : std::complex<double>(0.0, 0.0);
      const double mag = std::abs(a[r][c]);
      if (mag > scale) {
        scale = mag;
      }
    }
  }
  for (int col = 0; col < kSymComponents; ++col) {
    int pivot = col;
    for (int r = col + 1; r < kSymComponents; ++r) {
      if (std::abs(a[r][col]) > std::abs(a[pivot][col])) {
        pivot = r;
      }
    }
    if (std::abs(a[pivot][col]) <= kNewtonMinRelativePivot * scale) {
      throw std::runtime_error(
          "MechanicsCell::solveNewton: singular Newton system -- the "
          "per-mode matrix I + Ghat (K - C0) cannot be inverted (a "
          "negligible pivot relative to the largest entry)");
    }
    if (pivot != col) {
      for (int c = 0; c < 2 * kSymComponents; ++c) {
        std::swap(a[col][c], a[pivot][c]);
      }
    }
    const std::complex<double> d = a[col][col];
    for (int c = 0; c < 2 * kSymComponents; ++c) {
      a[col][c] /= d;
    }
    for (int r = 0; r < kSymComponents; ++r) {
      if (r == col) {
        continue;
      }
      const std::complex<double> f = a[r][col];
      if (f == std::complex<double>(0.0, 0.0)) {
        continue;
      }
      for (int c = 0; c < 2 * kSymComponents; ++c) {
        a[r][c] -= f * a[col][c];
      }
    }
  }
  for (int r = 0; r < kSymComponents; ++r) {
    std::complex<double> acc{0.0, 0.0};
    for (int c = 0; c < kSymComponents; ++c) {
      acc += a[r][kSymComponents + c] * rhs[c];
    }
    x[r] = acc;
  }
}

/**
 * \brief Check whether the law's tangent is spatially constant over the
 *        global grid to the roundoff floor (`kNewtonTangentSpread`).
 *
 * Returns `false` if any component varies spatially beyond the floor (never
 * throws on spatial heterogeneity, so the caller can dispatch to matrix-free
 * Newton-Krylov). Still throws on non-finite tangent entries (coordinated via
 * `core::collectiveFailure`).
 *
 * \param tangent  The 36 per-voxel tangent fields from the law.
 * \param mpi_comm The communicator (opaque `void*`).
 * \param k_out    OUT: 36 entries, row-major `K[a*6+b]` (populated when true).
 * \return `true` if all 36 tangent components are globally constant within the
 *         floor, `false` if spatially varying.
 * \throws std::runtime_error On any non-finite tangent entry.
 */
bool isTangentConstant(const std::vector<Field<double>>& tangent,
                         void* mpi_comm, double k_out[36]) {
  std::string local_nonfinite;
  for (int c = 0; c < kTangentComponents && local_nonfinite.empty(); ++c) {
    const Field<double>& t = tangent[static_cast<std::size_t>(c)];
    const int nx = t.extent(0);
    const int ny = t.extent(1);
    const int nz = t.extent(2);
    for (int k = 0; k < nz && local_nonfinite.empty(); ++k) {
      for (int j = 0; j < ny && local_nonfinite.empty(); ++j) {
        for (int i = 0; i < nx; ++i) {
          if (!std::isfinite(t.host(i, j, k))) {
            local_nonfinite =
                "MechanicsCell::solveNewton: the law's tangent contains a "
                "non-finite value at K[" +
                std::to_string(c / kSymComponents) + "," +
                std::to_string(c % kSymComponents) + "](" +
                std::to_string(i) + ", " + std::to_string(j) + ", " +
                std::to_string(k) + ")";
            break;
          }
        }
      }
    }
  }
  const std::string nonfinite_failure = core::collectiveFailure(
      local_nonfinite.empty(), local_nonfinite, mpi_comm);
  if (!nonfinite_failure.empty()) {
    throw std::runtime_error(nonfinite_failure);
  }

  bool is_const = true;
  for (int c = 0; c < kTangentComponents; ++c) {
    const Field<double>& t = tangent[static_cast<std::size_t>(c)];
    const std::array<double, 2> extremes =
        core::cell::globalMinmax(t, mpi_comm);
    const double spread = extremes[1] - extremes[0];
    if (!std::isfinite(extremes[0]) || !std::isfinite(extremes[1]) ||
        !std::isfinite(spread)) {
      throw std::runtime_error(
          "MechanicsCell::solveNewton: the law's tangent has non-finite "
          "global extremes at K[" +
          std::to_string(c / kSymComponents) + "," +
          std::to_string(c % kSymComponents) + "]");
    }
    const double scale =
        std::max(1.0, std::max(std::abs(extremes[0]), std::abs(extremes[1])));
    const double floor = kNewtonTangentSpread * scale;
    if (spread > floor) {
      is_const = false;
      break;
    }
    k_out[c] = (t.size() > 0) ? t.host(0, 0, 0) : extremes[0];
  }
  return is_const;
}

/**
 * \brief Solve an `m x m` symmetric positive-definite principal submatrix
 *        `C0_{SS} x = rhs` via Cholesky factorization (`m <= 6`).
 *
 * \param c0    Full 6x6 reference stiffness matrix `C0[a*6+b]`.
 * \param s_idx Component indices forming subset `S`.
 * \param rhs   Right-hand side vector of length `s_idx.size()`.
 * \param dx    OUT: solution vector of length `s_idx.size()`.
 */
void solveSpdSubmatrix(const double c0[36], const std::vector<int>& s_idx,
                         const double* rhs, double* dx) {
  const int m = static_cast<int>(s_idx.size());
  if (m == 0) return;
  double L[kSymComponents][kSymComponents] = {};
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = c0[s_idx[static_cast<std::size_t>(i)] * kSymComponents +
                      s_idx[static_cast<std::size_t>(j)]];
      for (int k = 0; k < j; ++k) {
        sum -= L[i][k] * L[j][k];
      }
      if (i == j) {
        if (!(sum > 0.0) || !std::isfinite(sum)) {
          throw std::runtime_error(
              "MechanicsCell: reference stiffness submatrix C0_SS is not SPD");
        }
        L[i][j] = std::sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  double y[kSymComponents] = {};
  for (int i = 0; i < m; ++i) {
    double sum = rhs[i];
    for (int k = 0; k < i; ++k) sum -= L[i][k] * y[k];
    y[i] = sum / L[i][i];
  }
  for (int i = m - 1; i >= 0; --i) {
    double sum = y[i];
    for (int k = i + 1; k < m; ++k) sum -= L[k][i] * dx[k];
    dx[i] = sum / L[i][i];
  }
}

bool hasStressComponents(const MacroLoad& load) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Stress) {
      return true;
    }
  }
  return false;
}

std::array<double, kSymComponents> computeInitialStrain(
    double lambda0, double mu0, const MacroLoad& load) {
  std::array<double, kSymComponents> e{};
  std::vector<int> s_idx;
  for (int a = 0; a < kSymComponents; ++a) {
    if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
      e[static_cast<std::size_t>(a)] = load.target[static_cast<std::size_t>(a)];
    } else {
      s_idx.push_back(a);
    }
  }
  if (s_idx.empty()) return e;
  double c0[36];
  buildReferenceStiffness(lambda0, mu0, c0);
  double rhs[kSymComponents] = {};
  double sol[kSymComponents] = {};
  for (std::size_t p = 0; p < s_idx.size(); ++p) {
    const int s = s_idx[p];
    double val = load.target[static_cast<std::size_t>(s)];
    for (int a = 0; a < kSymComponents; ++a) {
      if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
        val -= c0[s * kSymComponents + a] * e[static_cast<std::size_t>(a)];
      }
    }
    rhs[p] = val;
  }
  solveSpdSubmatrix(c0, s_idx, rhs, sol);
  for (std::size_t p = 0; p < s_idx.size(); ++p) {
    e[static_cast<std::size_t>(s_idx[p])] = sol[p];
  }
  return e;
}

double computeEta(double r2, const double mean_sig[kSymComponents],
                   const MacroLoad& load, double mu0, double ntot) {
  double stress_norm2 = 0.0;
  for (int a = 0; a < kSymComponents; ++a) {
    stress_norm2 += mean_sig[a] * mean_sig[a];
  }
  const double stress_norm = std::sqrt(stress_norm2);
  const double scale = (stress_norm > 0.0) ? stress_norm : mu0;
  const double eta_div = std::sqrt(r2) / (ntot * scale);

  double bc_err2 = 0.0;
  double target_norm2 = 0.0;
  bool has_stress = false;
  for (int a = 0; a < kSymComponents; ++a) {
    if (load.bc[static_cast<std::size_t>(a)] == ComponentBC::Stress) {
      has_stress = true;
      const double t = load.target[static_cast<std::size_t>(a)];
      const double diff = t - mean_sig[a];
      bc_err2 += diff * diff;
      target_norm2 += t * t;
    }
  }
  if (!has_stress) return eta_div;
  const double bc_scale = std::max(scale, std::sqrt(target_norm2));
  const double eta_bc = std::sqrt(bc_err2) / bc_scale;
  return std::hypot(eta_div, eta_bc);
}

/// The construction skeleton both constructors share: validation, the FFT
/// backend and the local slab it owns. (The frozen header declares no
/// private init helper, so the shared construction path lives in the
/// file-local builders below.)
struct Skeleton {
  std::unique_ptr<detail::CellFft> fft;
  FieldResidency residency{FieldResidency::Host};
  std::array<int, 3> low{0, 0, 0};
  /// The OUTBOX low corner (the spectral buffers' global origin; it equals
  /// `low` on every rank under the D2 invariant, x is never split).
  std::array<int, 3> out_low{0, 0, 0};
  /// The REAL slab extents (the backend's inbox).
  int nx{0};
  int ny{0};
  int nz{0};
  /// The SPECTRAL buffer extents (the backend's outbox; `Nx/2+1` along x
  /// under an r2c transform).
  int snx{0};
  int sny{0};
  int snz{0};
  /// `FftBackend::halfAxis()` (-1 c2c, 0 r2c along x): the residual
  /// monitor's mode weights.
  int half_axis{-1};
  int n_ranks{1};
  int my_rank{0};
};

/**
 * \brief Validate the global inputs, build the backend, and read the local
 *        slab off its inbox (the only authority on the real slab, the M2
 *        rule) and its spectral box off its outbox (docs/DESIGN_R2C.md A1).
 *
 * \param grid     The caller's grid (global extents and lengths).
 * \param mpi_comm The communicator (opaque `void*`).
 * \param fft_kind Which transform the backend implements.
 * \param execution Execution backend.
 * \param transport CUDA transpose transport.
 * \return The skeleton: the backend, the real and spectral extents, the
 *         half-spectrum axis and the rank info.
 * \throws std::invalid_argument On a null communicator or non-positive
 *         global extents.
 */
Skeleton buildSkeleton(const SpectralGrid& grid, void* mpi_comm,
                        FftKind fft_kind, ExecutionKind execution, CudaTransport transport) {
  if (mpi_comm == nullptr) {
    throw std::invalid_argument("MechanicsCell: mpi_comm must not be null");
  }
  if (grid.Nx <= 0 || grid.Ny <= 0 || grid.Nz <= 0) {
    throw std::invalid_argument("MechanicsCell: grid extents must be positive");
  }
  // The sanctioned MPI_Comm <-> void* boundary (house rule 5): mpi.h stays out
  // of the public headers.
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  Skeleton s;
  MPI_Comm_rank(comm, &s.my_rank);
  MPI_Comm_size(comm, &s.n_ranks);
  s.fft = std::make_unique<detail::CellFft>(fft_kind, std::array{grid.Nx, grid.Ny, grid.Nz},
                                            mpi_comm, execution, transport);
  s.residency = s.fft->residency();
  s.half_axis = s.fft->halfAxis();
  s.low = s.fft->origin();
  const auto real = s.fft->realShape();
  s.nx = real[0]; s.ny = real[1]; s.nz = real[2];
  s.out_low = s.fft->spectralOrigin();
  const auto spectral = s.fft->spectralShape();
  s.snx = spectral[0]; s.sny = spectral[1]; s.snz = spectral[2];
  return s;
}

/**
 * \brief Refuse a voxel field whose slab is not this rank's backend slab.
 *
 * The message mirrors M4's refusal shape: the conductivity/modulus must be
 * exactly this rank's slab, because a field built on the global grid would
 * be silently misindexed at np > 1.
 *
 * \param voxels The per-voxel coefficient field (local slab).
 * \param name   The parameter name, for the message.
 * \param nx     The backend slab extent along axis 0.
 * \param ny     The backend slab extent along axis 1.
 * \param nz     The backend slab extent along axis 2.
 * \throws std::invalid_argument On any extent mismatch. The CALLER runs this
 *         through core::collectiveGuard: the mismatch is rank-local data, so
 *         one rank's refusal must be reduced before the next collective or its
 *         peers block (the 2026-11-09 audit, A03).
 */
void checkFieldSlab(const Field<double>& voxels, const char* name, int nx,
                      int ny, int nz) {
  if (voxels.extent(0) != nx || voxels.extent(1) != ny ||
      voxels.extent(2) != nz) {
    throw std::invalid_argument(
        std::string(name) + " has local shape (" +
        std::to_string(voxels.extent(0)) + ", " +
        std::to_string(voxels.extent(1)) + ", " +
        std::to_string(voxels.extent(2)) +
        ") but this rank's backend slab is (" + std::to_string(nx) + ", " +
        std::to_string(ny) + ", " + std::to_string(nz) + ")");
  }
}

/**
 * \brief Resolve one reference Lame coefficient of the (lambda, mu)
 *        constructor: NaN -> the midpoint of the field's GLOBAL extremes
 *        (Willot's measured direct-scheme optimum, note D4); otherwise the
 *        explicit value.
 *
 * The extremes are global reductions (`core::cell::globalMinmax`): a
 * rank-local midpoint would differ from rank to rank and the operator would
 * not be one operator anymore.
 *
 * \param voxels     The per-voxel coefficient field (local slab).
 * \param ref        The requested reference; NaN means "midpoint".
 * \param mpi_comm   The communicator (opaque `void*`).
 * \param field_name The field's name, for the "midpoint" message.
 * \param ref_name   The reference's name, for both messages.
 * \return The resolved, validated reference.
 * \throws std::invalid_argument On a non-positive/non-finite explicit value,
 *         a midpoint that is not positive and finite, or rank disagreement on
 *         whether auto-midpoint is requested.
 * \throws std::runtime_error If local voxel access/reduction fails on any rank
 *         (coordinated through core::collectiveFailure before MPI_Allreduce).
 */
double resolveReference(const Field<double>& voxels, double ref,
                         void* mpi_comm, const char* field_name,
                         const char* ref_name) {
  MPI_Comm comm = core::toMpiComm(mpi_comm);
  const int local_auto = std::isnan(ref) ? 1 : 0;
  int min_auto = local_auto;
  int max_auto = local_auto;
  MPI_Allreduce(&local_auto, &min_auto, 1, MPI_INT, MPI_MIN, comm);
  MPI_Allreduce(&local_auto, &max_auto, 1, MPI_INT, MPI_MAX, comm);
  if (min_auto != max_auto) {
    throw std::invalid_argument(
        std::string("MechanicsCell: ") + ref_name +
        " must either be NaN (auto midpoint) on every rank or an explicit "
        "value on every rank");
  }

  if (!std::isnan(ref)) {
    std::string local_error;
    if (!(ref > 0.0) || !std::isfinite(ref)) {
      local_error = std::string("MechanicsCell: ") + ref_name +
                    " must be positive and finite";
    }
    const std::string failure =
        core::collectiveFailure(local_error.empty(), local_error, mpi_comm);
    if (!failure.empty()) {
      throw std::invalid_argument(failure);
    }
    return ref;
  }

  const std::array<double, 2> extremes = detail::dispatchExec(
      execOf(voxels.residency()), [&](auto tag) {
        return resolveReferenceImpl<typename decltype(tag)::type>(voxels,
                                                                    mpi_comm);
      });
  const double midpoint = 0.5 * (extremes[0] + extremes[1]);
  if (!(midpoint > 0.0) || !std::isfinite(midpoint)) {
    throw std::invalid_argument(
        std::string("MechanicsCell: the midpoint of the ") + field_name +
        " extremes is not positive and finite; pass an explicit " + ref_name);
  }
  return midpoint;
}

/// The per-component workspace both constructors share (see Skeleton): the
/// Green operator, the six-per-component buffer set and the accelerator.
struct Workspace {
  std::unique_ptr<GreenOperator> green_op;
  std::vector<Field<double>> eps;
  std::vector<Field<double>> sigma;
  std::vector<Field<double>> tau;
  std::vector<Field<std::complex<double>>> eps_hat;
  std::vector<Field<std::complex<double>>> tau_hat;
  std::vector<Field<std::complex<double>>> corr_hat;
  std::vector<Field<double>> g_eps;
  std::vector<Field<double>> fp_residual;
  std::unique_ptr<core::Anderson> anderson;
};

/**
 * \brief Build the Green operator and the per-component buffer set on the
 *        local slab (real) and the backend's outbox (spectral).
 *
 * The operator's own grid carries the GLOBAL extents and physical wave
 * numbers plus this rank's global-mode offsets (the M2 rule: a
 * local-index-only symbol would collapse the operator at np = Ny), taken
 * from the OUTBOX low corner (docs/DESIGN_R2C.md A1/A3). Every real buffer
 * is the LOCAL slab, every spectral buffer the OUTBOX, never the global
 * grid.
 *
 * \param grid      The caller's grid.
 * \param skeleton  The slab and backend facts from buildSkeleton.
 * \param d         The dimensionality (2 or 3).
 * \param kind      Which Green operator.
 * \param lambda0   The reference first Lame coefficient.
 * \param mu0       The reference shear modulus.
 * \param use_anderson Build the AA(m) accelerator.
 * \param mpi_comm  The communicator (opaque `void*`).
 * \return The workspace, ready to be moved into the members.
 */
Workspace buildWorkspace(const SpectralGrid& grid, const Skeleton& skeleton,
                          int d, GreenOperatorKind kind, double lambda0,
                          double mu0, bool use_anderson, void* mpi_comm) {
  Workspace ws;

  // The operator's grid: global extents and physical wave numbers plus this
  // rank's global-mode offsets, taken from the OUTBOX low corner
  // (docs/DESIGN_R2C.md A1/A3: the spectral buffers' origin; it equals the
  // inbox one because x is never split).
  const SpectralGrid g(grid.Nx, grid.Ny, grid.Nz, grid.Lx, grid.Ly, grid.Lz,
                       skeleton.out_low[0], skeleton.out_low[1],
                       skeleton.out_low[2]);
  ws.green_op = std::make_unique<GreenOperator>(
      skeleton.snx, skeleton.sny, skeleton.snz, g, d, kind, lambda0, mu0,
      skeleton.half_axis);

  ws.eps.reserve(static_cast<std::size_t>(kSymComponents));
  ws.sigma.reserve(static_cast<std::size_t>(kSymComponents));
  ws.tau.reserve(static_cast<std::size_t>(kSymComponents));
  ws.eps_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.tau_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.corr_hat.reserve(static_cast<std::size_t>(kSymComponents));
  ws.g_eps.reserve(static_cast<std::size_t>(kSymComponents));
  ws.fp_residual.reserve(static_cast<std::size_t>(kSymComponents));
  for (int a = 0; a < kSymComponents; ++a) {
    const std::string tag = std::to_string(a);
    const auto r = skeleton.residency;
    ws.eps.emplace_back("eps_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    ws.sigma.emplace_back("sigma_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    ws.tau.emplace_back("tau_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    // The spectral fields are sized from the OUTBOX (docs/DESIGN_R2C.md A2).
    ws.eps_hat.emplace_back("eps_hat_" + tag, skeleton.snx, skeleton.sny,
                            skeleton.snz, r);
    ws.tau_hat.emplace_back("tau_hat_" + tag, skeleton.snx, skeleton.sny,
                            skeleton.snz, r);
    ws.corr_hat.emplace_back("corr_hat_" + tag, skeleton.snx, skeleton.sny,
                             skeleton.snz, r);
    ws.g_eps.emplace_back("g_eps_" + tag, skeleton.nx, skeleton.ny, skeleton.nz, r);
    ws.fp_residual.emplace_back("fp_residual_" + tag, skeleton.nx, skeleton.ny,
                                skeleton.nz, r);
  }

  // Field constructors allocate zero-initialized storage in both Host and
  // Device spaces; eps_ = 0 is the "no load yet" state until
  // setAppliedStrain() / setMacroLoad() establishes a load.

  // `FftBackend::forward` takes the real field directly (docs/DESIGN_R2C.md
  // D3), so `corr_hat_` no longer doubles as an embed staging slot: it is
  // only used by the direct 6x6 homogeneous-tangent Newton path.

  if (use_anderson) {
    // The component count is kSymComponents (6), NOT d (2 or 3): the M5
    // iterate carries all six symmetric components, the zeros included.
    ws.anderson = std::make_unique<core::Anderson>(
        skeleton.nx, skeleton.ny, skeleton.nz, kSymComponents, kAndersonM,
        mpi_comm, skeleton.residency);
  }
  return ws;
}

}  // namespace

void MechanicsCell::assembleTauDispatch(
    int nx, int ny, int nz, double lambda0, double mu0,
    FieldResidency residency, const std::vector<Field<double>>& eps,
    const std::vector<Field<double>>& sigma, std::vector<Field<double>>& tau) {
  (void)nx;
  (void)ny;
  (void)nz;
  detail::dispatchExec(execOf(residency), [&](auto tag) {
    assembleTauImpl<typename decltype(tag)::type>(lambda0, mu0, eps, sigma,
                                                    tau);
  });
}

void MechanicsCell::sumSixFields(const std::vector<Field<double>>& fields,
                                   FieldResidency residency,
                                   double out[kSymComponents]) {
  detail::dispatchExec(execOf(residency), [&](auto tag) {
    sumFieldsImpl<typename decltype(tag)::type, kSymComponents>(
        fields, nullptr, out);
  });
}

/**
 * \brief Construct the cell with the built-in isotropic law: backend first,
 *        then the slab check, the references, the law, the operator and the
 *        buffers.
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h; repeating them here would create a second parameter
 * section for the same argument, which Doxygen reports as a warning. The
 * construction order is load-bearing: the backend is built first because its
 * inbox is the only authority on the local slab, the voxel fields are checked
 * against that slab before anything consumes them, and lambda0/mu0 are
 * resolved before the Green operator, which consumes them. The shared path
 * lives in the file-local buildSkeleton/buildWorkspace builders because the
 * frozen header declares no private init helper.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         a voxel-field slab mismatch, a non-positive/non-finite reference
 *         (explicit or midpoint), or a non-physical Lame value (from
 *         IsotropicLaw).
 */
MechanicsCell::MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                             const Field<double>& lambda_voxels,
                             const Field<double>& mu_voxels,
                             GreenOperatorKind kind, double lambda_ref,
                             double mu_ref, bool use_anderson,
                             FftKind fft_kind, ExecutionKind execution, CudaTransport transport)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      lambda0_(0.0),
      mu0_(0.0),
      Lx_(grid.Lx),
      Ly_(grid.Ly),
      Lz_(grid.Lz),
      use_anderson_(use_anderson),
      load_{},
      E_cur_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      has_load_(false),
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      law_(nullptr) {
  Skeleton skel = buildSkeleton(grid, mpi_comm_, fft_kind, execution, transport);
  nx_ = skel.nx;
  ny_ = skel.ny;
  nz_ = skel.nz;
  sx_ = skel.snx;
  sy_ = skel.sny;
  sz_ = skel.snz;
  n_ranks_ = skel.n_ranks;
  my_rank_ = skel.my_rank;
  fft_ = std::move(skel.fft);

  // The 2026-11-09 audit, A03: every one of these checks reads THIS rank's
  // voxel data, so a refusal must be reduced before the next collective
  // (resolveReference's globalMinmax, then buildWorkspace). Each stage is
  // its own guard so a failure in the first cannot leave a peer inside the
  // second's reduction.
  core::collectiveGuard(mpi_comm_, "MechanicsCell", [&] {
    checkFieldSlab(lambda_voxels, "lambda_voxels", nx_, ny_, nz_);
    checkFieldSlab(mu_voxels, "mu_voxels", nx_, ny_, nz_);
    for (const auto* voxels : {&lambda_voxels, &mu_voxels}) {
      if (execution == ExecutionKind::Host) {
        detail::FieldAccess::check<detail::HostExec>(*voxels);
      } else {
        detail::dispatchExec(execOf(voxels->residency()), [&](auto tag) {
          detail::FieldAccess::check<typename decltype(tag)::type>(*voxels);
        });
      }
    }
  });
  lambda0_ = resolveReference(lambda_voxels, lambda_ref, mpi_comm_,
                               "lambda_voxels", "lambda_ref");
  mu0_ = resolveReference(mu_voxels, mu_ref, mpi_comm_, "mu_voxels",
                           "mu_ref");

  // The built-in law is OWNED here (the header documents the ownership); its
  // constructor re-validates the voxel values (non-physical Lamé coefficients
  // are a loud refusal, not a NaN that propagates into a plausible C*). That
  // refusal is rank-local data too, so it is coordinated before the operator
  // is built.
  core::collectiveGuard(mpi_comm_, "MechanicsCell", [&] {
    owned_law_ = std::make_unique<IsotropicLaw>(lambda_voxels, mu_voxels, execution);
  });
  law_ = owned_law_.get();

  // No halo code, no face code and no multi-axis decomposition refusal
  // anywhere in this driver, deliberately: under the voxel-centered
  // constitutive sampling (docs/DESIGN_M5_ELASTICITY.md section 3(b), v3)
  // the constitutive work is pointwise at voxel centres and the monitor is
  // spectral, so the tensor path has NO real-space stencil. M4's single-axis
  // restriction was a halo limitation (its D9) and therefore does not apply
  // here; a multi-axis decomposition is handled by the global-mode offsets
  // the operator's grid already carries.
  Workspace ws = buildWorkspace(grid, skel, d_, kind_, lambda0_, mu0_,
                                 use_anderson_, mpi_comm_);
  green_op_ = std::move(ws.green_op);
  eps_ = std::move(ws.eps);
  sigma_ = std::move(ws.sigma);
  tau_ = std::move(ws.tau);
  eps_hat_ = std::move(ws.eps_hat);
  tau_hat_ = std::move(ws.tau_hat);
  corr_hat_ = std::move(ws.corr_hat);
  g_eps_ = std::move(ws.g_eps);
  fp_residual_ = std::move(ws.fp_residual);
  anderson_ = std::move(ws.anderson);
}

/**
 * \brief Construct the cell with an explicit local law (the MGIS path, or a
 *        test-local anisotropic law).
 *
 * Parameter documentation and the refusal conditions live on the declaration
 * in MechanicsCell.h. The law is BORROWED (the caller must outlive the cell);
 * the reference medium is REQUIRED here (note D4): a law exposes no voxel
 * moduli to derive Willot's midpoint from, so `kAutoMidpoint` (NaN) is not
 * positive and the check below refuses it.
 *
 * \throws std::invalid_argument On a null communicator, non-positive extents,
 *         or a non-positive/non-finite lambda_ref or mu_ref.
 */
MechanicsCell::MechanicsCell(const SpectralGrid& grid, void* mpi_comm,
                             LocalLaw& law, GreenOperatorKind kind,
                             double lambda_ref, double mu_ref,
                             bool use_anderson, FftKind fft_kind,
                             ExecutionKind execution, CudaTransport transport)
    : mpi_comm_(mpi_comm),
      d_((grid.Nz > 1) ? 3 : 2),
      kind_(kind),
      lambda0_(0.0),
      mu0_(0.0),
      Lx_(grid.Lx),
      Ly_(grid.Ly),
      Lz_(grid.Lz),
      use_anderson_(use_anderson),
      load_{},
      E_cur_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
      has_load_(false),
      nx_(0),
      ny_(0),
      nz_(0),
      sx_(0),
      sy_(0),
      sz_(0),
      Nx_(grid.Nx),
      Ny_(grid.Ny),
      Nz_(grid.Nz),
      n_ranks_(1),
      my_rank_(0),
      law_(&law) {
  if (!mpi_comm_) throw std::invalid_argument("MechanicsCell: mpi_comm must not be null");
  core::collectiveGuard(mpi_comm_, "MechanicsCell: law execution", [&] {
    if (!law.supportsExecution(execution))
      throw std::invalid_argument("constitutive law does not support requested execution");
  });
  Skeleton skel = buildSkeleton(grid, mpi_comm_, fft_kind, execution, transport);
  nx_ = skel.nx;
  ny_ = skel.ny;
  nz_ = skel.nz;
  sx_ = skel.snx;
  sy_ = skel.sny;
  sz_ = skel.snz;
  n_ranks_ = skel.n_ranks;
  my_rank_ = skel.my_rank;
  fft_ = std::move(skel.fft);

  if (!(lambda_ref > 0.0) || !std::isfinite(lambda_ref)) {
    throw std::invalid_argument(
        "MechanicsCell: lambda_ref must be positive and finite (a LocalLaw "
        "has no voxel moduli to derive a midpoint from)");
  }
  if (!(mu_ref > 0.0) || !std::isfinite(mu_ref)) {
    throw std::invalid_argument(
        "MechanicsCell: mu_ref must be positive and finite (a LocalLaw has no "
        "voxel moduli to derive a midpoint from)");
  }
  lambda0_ = lambda_ref;
  mu0_ = mu_ref;

  // See the (lambda, mu) constructor: no real-space stencil, no halo, no
  // multi-axis refusal (section 3(b), v3).
  Workspace ws = buildWorkspace(grid, skel, d_, kind_, lambda0_, mu0_,
                                 use_anderson_, mpi_comm_);
  green_op_ = std::move(ws.green_op);
  eps_ = std::move(ws.eps);
  sigma_ = std::move(ws.sigma);
  tau_ = std::move(ws.tau);
  eps_hat_ = std::move(ws.eps_hat);
  tau_hat_ = std::move(ws.tau_hat);
  corr_hat_ = std::move(ws.corr_hat);
  g_eps_ = std::move(ws.g_eps);
  fp_residual_ = std::move(ws.fp_residual);
  anderson_ = std::move(ws.anderson);
}

MechanicsCell::~MechanicsCell() = default;
MechanicsCell::MechanicsCell(MechanicsCell&&) noexcept = default;
MechanicsCell& MechanicsCell::operator=(MechanicsCell&&) noexcept = default;

/**
 * \brief The dimensionality (2 or 3).
 * \return 2 when the grid is a single plane, 3 otherwise.
 */
int MechanicsCell::d() const { return d_; }

/**
 * \brief Set an arbitrary finite macroscopic strain and reset the iterate.
 *
 * Parameter documentation and refusal conditions live on the declaration
 * in MechanicsCell.h.
 *
 * \throws std::invalid_argument If any component is non-finite, or if `E[2]`
 *         is non-zero in a 2D run.
 */
void MechanicsCell::setAppliedStrain(
    const std::array<double, kSymComponents>& E) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (!std::isfinite(E[static_cast<std::size_t>(a)])) {
      throw std::invalid_argument(
          "MechanicsCell::setAppliedStrain: strain components must be finite");
    }
  }
  if (d_ == 2 && E[2] != 0.0) {
    throw std::invalid_argument(
        "MechanicsCell::setAppliedStrain: the zz load is refused in a 2D run "
        "(eps_zz == 0 is the generalized plane-strain constraint)");
  }
  setMacroLoad(MacroLoad::strain(E));
}

/**
 * \brief Set an arbitrary finite macroscopic stress and reset the iterate.
 *
 * \throws std::invalid_argument If any component is non-finite, or if
 *         `Sigma[2] != 0.0` in a 2D run.
 */
void MechanicsCell::setAppliedStress(
    const std::array<double, kSymComponents>& Sigma) {
  setMacroLoad(MacroLoad::stress(Sigma));
}

/**
 * \brief Set an arbitrary finite mixed strain/stress macroscopic load and
 *        reset the iterate.
 *
 * \throws std::invalid_argument If any target component is non-finite, or if
 *         `target[2] != 0.0` in a 2D run.
 */
void MechanicsCell::setMacroLoad(const MacroLoad& load) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (!std::isfinite(load.target[static_cast<std::size_t>(a)])) {
      throw std::invalid_argument(
          "MechanicsCell::setMacroLoad: target components must be finite");
    }
  }
  if (d_ == 2 && load.target[2] != 0.0) {
    throw std::invalid_argument(
        "MechanicsCell::setMacroLoad: zz target must be 0.0 in a 2D run "
        "(plane strain or plane stress)");
  }
  load_ = load;
  E_cur_ = computeInitialStrain(lambda0_, mu0_, load_);
  has_load_ = true;

  core::collectiveGuard(mpi_comm_, "MechanicsCell::setMacroLoad", [&] {
    for (int a = 0; a < kSymComponents; ++a) {
      fft_->checkIterate(eps_[static_cast<std::size_t>(a)], "strain", a);
    }
    detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
      using Exec = typename decltype(tag)::type;
      for (int a = 0; a < kSymComponents; ++a) {
        detail::FieldAccess::check<Exec>(eps_[static_cast<std::size_t>(a)]);
      }
    });
  });
  for (int a = 0; a < kSymComponents; ++a) {
    const auto idx = static_cast<std::size_t>(a);
    detail::FieldOps::fill(eps_[idx], E_cur_[idx]);
  }
  forwardSix(*fft_, eps_, eps_hat_);

  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Set an arbitrary macroscopic strain, optionally warm-starting.
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h.
 */
void MechanicsCell::setMacroStrain(
    const std::array<double, kSymComponents>& E, bool reset_iterate) {
  for (int a = 0; a < kSymComponents; ++a) {
    if (!std::isfinite(E[static_cast<std::size_t>(a)])) {
      throw std::invalid_argument(
          "MechanicsCell::setMacroStrain: strain component " +
          std::to_string(a) + " must be finite");
    }
  }
  if (d_ == 2 && E[2] != 0.0) {
    throw std::invalid_argument(
        "MechanicsCell::setMacroStrain: eps_zz must be 0.0 in a 2D run "
        "(generalized plane-strain constraint)");
  }
  load_ = MacroLoad::strain(E);
  E_cur_ = E;
  has_load_ = true;

  if (reset_iterate) {
    core::collectiveGuard(mpi_comm_, "MechanicsCell::setMacroStrain", [&] {
      for (int a = 0; a < kSymComponents; ++a) {
        fft_->checkIterate(eps_[static_cast<std::size_t>(a)], "strain", a);
      }
      detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
        using Exec = typename decltype(tag)::type;
        for (int a = 0; a < kSymComponents; ++a) {
          detail::FieldAccess::check<Exec>(eps_[static_cast<std::size_t>(a)]);
        }
      });
    });
    for (int a = 0; a < kSymComponents; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      detail::FieldOps::fill(eps_[idx], E_cur_[idx]);
    }
    forwardSix(*fft_, eps_, eps_hat_);
  }
  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Update the reference Lamé moduli and rebuild only the Green operator.
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h.
 */
void MechanicsCell::setReferenceModuli(double lambda_ref, double mu_ref) {
  if (!(lambda_ref > 0.0) || !std::isfinite(lambda_ref)) {
    throw std::invalid_argument(
        "MechanicsCell::setReferenceModuli: lambda_ref must be positive and "
        "finite");
  }
  if (!(mu_ref > 0.0) || !std::isfinite(mu_ref)) {
    throw std::invalid_argument(
        "MechanicsCell::setReferenceModuli: mu_ref must be positive and "
        "finite");
  }
  lambda0_ = lambda_ref;
  mu0_ = mu_ref;
  const auto out_low = fft_->spectralOrigin();
  const SpectralGrid g(Nx_, Ny_, Nz_, Lx_, Ly_, Lz_, out_low[0], out_low[1],
                       out_low[2]);
  green_op_ = std::make_unique<GreenOperator>(sx_, sy_, sz_, g, d_, kind_,
                                              lambda0_, mu0_, fft_->halfAxis());
  if (anderson_) {
    anderson_->reset();
  }
}

/**
 * \brief Inclusive global low corner of this rank's real slab.
 * \return The backend inbox origin.
 */
std::array<int, 3> MechanicsCell::localLow() const { return fft_->origin(); }

/**
 * \brief Inclusive global high corner of this rank's real slab.
 * \return The origin plus the local extents minus one.
 */
std::array<int, 3> MechanicsCell::localHigh() const {
  const auto low = fft_->origin();
  return {low[0] + nx_ - 1, low[1] + ny_ - 1, low[2] + nz_ - 1};
}

bool MechanicsCell::solveNewton(int max_iter, double eta_tol) {
  return solveNewton(max_iter, eta_tol, NewtonOptions{});
}

bool MechanicsCell::solveNewton(int max_iter, double eta_tol,
                                 const NewtonOptions& opts) {
  iterations_ = 0;
  residual_ = std::numeric_limits<double>::infinity();
  if (!has_load_) {
    throw std::runtime_error(
        "MechanicsCell::solveNewton: no applied load -- call "
        "setAppliedStrain(), setAppliedStress(), or setMacroLoad() first");
  }
  if (!law_->supportsTangent()) {
    throw std::runtime_error(
        "MechanicsCell::solveNewton: the law supports no consistent tangent "
        "(supportsTangent() is false). The Newton driver requires "
        "LocalLaw::stressAndTangent; the MGIS path maps this to "
        "INTEGRATION_CONSISTENT_TANGENT_OPERATOR");
  }
  if (max_iter < 0 || !(eta_tol >= 0.0) || !std::isfinite(eta_tol) ||
      !(opts.krylov_rtol > 0.0 && opts.krylov_rtol < 1.0) ||
      opts.krylov_max_iter < 1 || opts.krylov_restart < 1 ||
      !(opts.armijo_c1 >= 0.0) || !std::isfinite(opts.armijo_c1) ||
      opts.max_backtracks < 0) {
    throw std::invalid_argument(
        "MechanicsCell::solveNewton: invalid Newton or Krylov options");
  }

  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  const auto low = fft_->spectralOrigin();
  const FieldResidency residency = fft_->residency();
  const bool is_device = (residency == FieldResidency::Device);
  const bool has_stress_bc = hasStressComponents(load_);
  const std::size_t n_voxels =
      static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_) *
      static_cast<std::size_t>(nz_);

  core::collectiveGuard(mpi_comm_, "MechanicsCell::solveNewton", [&] {
    for (int a = 0; a < kSymComponents; ++a) {
      fft_->checkIterate(eps_[static_cast<std::size_t>(a)], "strain", a);
    }
    detail::dispatchExec(execOf(residency), [&](auto tag) {
      using Exec = typename decltype(tag)::type;
      for (int a = 0; a < kSymComponents; ++a) {
        detail::FieldAccess::check<Exec>(eps_[static_cast<std::size_t>(a)]);
      }
    });
  });

  forwardSix(*fft_, eps_, eps_hat_);

  std::vector<Field<double>> tangent;
  tangent.reserve(static_cast<std::size_t>(kTangentComponents));
  for (int c = 0; c < kTangentComponents; ++c) {
    tangent.emplace_back("K_" + std::to_string(c), nx_, ny_, nz_, residency);
  }

  double c0[36];
  buildReferenceStiffness(lambda0_, mu0_, c0);

  // Lazy Newton-Krylov scratch (only allocated when the NK path is entered).
  std::unique_ptr<NkWorkspace> nk_ws;

  for (int it = 0; it < max_iter; ++it) {
    core::collectiveGuard(mpi_comm_, "MechanicsCell::solveNewton", [&] {
      law_->stressAndTangent(eps_, sigma_, tangent);
      for (int c = 0; c < kTangentComponents; ++c) {
        if (!detail::FieldOps::finite(tangent[static_cast<std::size_t>(c)])) {
          throw std::runtime_error(
              "MechanicsCell::solveNewton: the law's tangent contains a "
              "non-finite value at K[" +
              std::to_string(c / kSymComponents) + "," +
              std::to_string(c % kSymComponents) + "]");
        }
      }
    });

    assembleTauDispatch(nx_, ny_, nz_, lambda0_, mu0_, residency, eps_,
                          sigma_, tau_);
    runFftPair();

    // Monitor reduction: r2, sigma sums, and eps sums in one Allreduce.
    std::array<double, 1 + 2 * kSymComponents> packed{};
    packed[0] = green_op_->residualNorm2Local(eps_hat_, tau_hat_);
    sumSixFields(sigma_, residency, packed.data() + 1);
    sumSixFields(eps_, residency, packed.data() + 1 + kSymComponents);
    MPI_Allreduce(MPI_IN_PLACE, packed.data(), 1 + 2 * kSymComponents,
                  MPI_DOUBLE, MPI_SUM, comm);

    const double r2 = packed[0];
    double mean_sig[kSymComponents];
    double mean_eps[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) {
      mean_sig[a] = packed[1 + static_cast<std::size_t>(a)] / ntot;
      mean_eps[a] =
          packed[1 + kSymComponents + static_cast<std::size_t>(a)] / ntot;
    }

    const double eta = computeEta(r2, mean_sig, load_, mu0_, ntot);
    residual_ = eta;
    iterations_ = it + 1;
    if (it >= kFirstProjectedIteration && eta <= eta_tol) {
      computeMeans();
      return true;
    }

    double k_const[36];
    const bool use_direct =
        !is_device && !has_stress_bc &&
        isTangentConstant(tangent, mpi_comm_, k_const);

    if (use_direct) {
      green_op_->applyOperator(tau_hat_, corr_hat_);
      core::cell::injectMeanMode(low, corr_hat_, load_.target.data(),
                                   kSymComponents, ntot);
      for (int a = 0; a < kSymComponents; ++a) {
        Field<std::complex<double>>& fa = tau_hat_[static_cast<std::size_t>(a)];
        const Field<std::complex<double>>& ea =
            eps_hat_[static_cast<std::size_t>(a)];
        const Field<std::complex<double>>& ga =
            corr_hat_[static_cast<std::size_t>(a)];
        Runtime::forEach3d(sx_, sy_, sz_, [&](Index3D c) {
          fa.host(c.i, c.j, c.k) =
              ea.host(c.i, c.j, c.k) - ga.host(c.i, c.j, c.k);
        });
      }

      double d[36];
      for (int c = 0; c < kTangentComponents; ++c) {
        d[c] = k_const[c] - c0[c];
      }
      core::collectiveGuard(mpi_comm_, "MechanicsCell::solveNewton", [&] {
        for (int kk = 0; kk < sz_; ++kk) {
          for (int jj = 0; jj < sy_; ++jj) {
            for (int ii = 0; ii < sx_; ++ii) {
              std::complex<double> s_hat[36];
              green_op_->symbol(low[0] + ii, low[1] + jj, low[2] + kk, s_hat);
              std::complex<double> m[36];
              for (int a = 0; a < kSymComponents; ++a) {
                for (int b = 0; b < kSymComponents; ++b) {
                  std::complex<double> acc =
                      (a == b) ? std::complex<double>(1.0, 0.0)
                               : std::complex<double>(0.0, 0.0);
                  for (int c = 0; c < kSymComponents; ++c) {
                    acc -= s_hat[a * kSymComponents + c] *
                           d[c * kSymComponents + b];
                  }
                  m[a * kSymComponents + b] = acc;
                }
              }
              std::complex<double> rhs[6];
              std::complex<double> delta[6];
              for (int a = 0; a < kSymComponents; ++a) {
                rhs[a] =
                    -tau_hat_[static_cast<std::size_t>(a)].host(ii, jj, kk);
              }
              solveDense6x6(m, rhs, delta);
              for (int a = 0; a < kSymComponents; ++a) {
                corr_hat_[static_cast<std::size_t>(a)].host(ii, jj, kk) =
                    delta[a];
              }
            }
          }
        }
      });

      inverseSix(*fft_, corr_hat_, g_eps_);
      for (int a = 0; a < kSymComponents; ++a) {
        Field<double>& xa = eps_[static_cast<std::size_t>(a)];
        const Field<double>& da = g_eps_[static_cast<std::size_t>(a)];
        Runtime::forEach3d(nx_, ny_, nz_, [&](Index3D c) {
          xa.host(c.i, c.j, c.k) += da.host(c.i, c.j, c.k);
        });
      }
      forwardSix(*fft_, eps_, eps_hat_);
      continue;
    }

    // ---- Matrix-free Newton-Krylov (Host and Device) -----------------------
    if (!nk_ws) {
      nk_ws = makeNkWorkspace(nx_, ny_, nz_, sx_, sy_, sz_, residency);
    }
    detail::dispatchExec(execOf(residency), [&](auto tag) {
      solveNewtonKrylovImpl<typename decltype(tag)::type>(
          mpi_comm_, lambda0_, mu0_, load_, *law_, *fft_, *green_op_, opts,
          ntot, nx_, ny_, nz_, n_voxels, mean_eps, mean_sig, tangent, eps_,
          tau_hat_, eps_hat_, *nk_ws);
    });
  }

  core::collectiveGuard(mpi_comm_, "MechanicsCell::solveNewton",
                         [&] { law_->stress(eps_, sigma_); });
  computeMeans();
  return false;
}

/**
 * \brief Run the fixed-point iteration to the monitor tolerance.
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h; the
 * declaration also documents the \return value.
 *
 * \throws std::runtime_error If no applied load was set.
 */
bool MechanicsCell::solve(int max_iter, double eta_tol) {
  iterations_ = 0;
  residual_ = std::numeric_limits<double>::infinity();
  if (!has_load_) {
    throw std::runtime_error(
        "MechanicsCell::solve: no applied load -- call "
        "setAppliedStrain(), setAppliedStress(), or setMacroLoad() first");
  }
  MPI_Comm comm = core::toMpiComm(mpi_comm_);
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  const FieldResidency residency = fft_->residency();
  const bool has_stress_bc = hasStressComponents(load_);
  std::vector<int> stress_indices;
  if (has_stress_bc) {
    for (int a = 0; a < kSymComponents; ++a) {
      if (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Stress) {
        stress_indices.push_back(a);
      }
    }
  }
  double c0[36];
  if (has_stress_bc) {
    buildReferenceStiffness(lambda0_, mu0_, c0);
  }

  core::collectiveGuard(mpi_comm_, "MechanicsCell::solve", [&] {
    for (int a = 0; a < kSymComponents; ++a) {
      fft_->checkIterate(eps_[static_cast<std::size_t>(a)], "strain", a);
    }
    detail::dispatchExec(execOf(residency), [&](auto tag) {
      using Exec = typename decltype(tag)::type;
      for (int a = 0; a < kSymComponents; ++a) {
        detail::FieldAccess::check<Exec>(eps_[static_cast<std::size_t>(a)]);
      }
    });
  });
  forwardSix(*fft_, eps_, eps_hat_);

  for (int it = 0; it < max_iter; ++it) {
    assemblePolarisation();
    runFftPair();

    std::array<double, 1 + 2 * kSymComponents> packed{};
    packed[0] = green_op_->residualNorm2Local(eps_hat_, tau_hat_);
    sumSixFields(sigma_, residency, packed.data() + 1);
    const int n_reduce =
        has_stress_bc ? (1 + 2 * kSymComponents) : (1 + kSymComponents);
    if (has_stress_bc) {
      sumSixFields(eps_, residency, packed.data() + 1 + kSymComponents);
    }
    MPI_Allreduce(MPI_IN_PLACE, packed.data(), n_reduce, MPI_DOUBLE, MPI_SUM,
                  comm);
    const double r2 = packed[0];

    double mean_sig[kSymComponents];
    for (int a = 0; a < kSymComponents; ++a) {
      mean_sig[a] = packed[1 + static_cast<std::size_t>(a)] / ntot;
    }

    const double eta = computeEta(r2, mean_sig, load_, mu0_, ntot);
    residual_ = eta;
    iterations_ = it + 1;
    if (it >= kFirstProjectedIteration && eta <= eta_tol) {
      computeMeans();
      return true;
    }

    if (has_stress_bc) {
      double mean_eps[kSymComponents];
      for (int a = 0; a < kSymComponents; ++a) {
        mean_eps[a] =
            packed[1 + kSymComponents + static_cast<std::size_t>(a)] / ntot;
      }
      double rhs_s[kSymComponents]{};
      double de_s[kSymComponents]{};
      for (std::size_t p = 0; p < stress_indices.size(); ++p) {
        const int s = stress_indices[p];
        rhs_s[p] = load_.target[static_cast<std::size_t>(s)] - mean_sig[s];
      }
      solveSpdSubmatrix(c0, stress_indices, rhs_s, de_s);
      for (int a = 0; a < kSymComponents; ++a) {
        if (load_.bc[static_cast<std::size_t>(a)] == ComponentBC::Strain) {
          E_cur_[static_cast<std::size_t>(a)] =
              load_.target[static_cast<std::size_t>(a)];
        }
      }
      for (std::size_t p = 0; p < stress_indices.size(); ++p) {
        const int s = stress_indices[p];
        E_cur_[static_cast<std::size_t>(s)] = mean_eps[s] + de_s[p];
      }
    }

    applyOperatorWithEMode();

    if (anderson_) {
      inverseSix(*fft_, eps_hat_, g_eps_);
      detail::dispatchExec(execOf(residency), [&](auto tag) {
        computeFpResidualImpl<typename decltype(tag)::type>(
            g_eps_, eps_, fp_residual_);
      });
      std::vector<Field<double>*> xs;
      std::vector<Field<double>*> gs;
      std::vector<Field<double>*> fs;
      xs.reserve(static_cast<std::size_t>(kSymComponents));
      gs.reserve(static_cast<std::size_t>(kSymComponents));
      fs.reserve(static_cast<std::size_t>(kSymComponents));
      for (int a = 0; a < kSymComponents; ++a) {
        xs.push_back(&eps_[static_cast<std::size_t>(a)]);
        gs.push_back(&g_eps_[static_cast<std::size_t>(a)]);
        fs.push_back(&fp_residual_[static_cast<std::size_t>(a)]);
      }
      anderson_->step(xs, gs, fs);
      forwardSix(*fft_, eps_, eps_hat_);
    } else {
      inverseSix(*fft_, eps_hat_, eps_);
    }
  }

  core::collectiveGuard(mpi_comm_, "MechanicsCell::solve",
                         [&] { law_->stress(eps_, sigma_); });
  computeMeans();
  return false;
}

const Field<double>& MechanicsCell::strain(int component) const {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::strain: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component strain vector (TFEL order)");
  }
  return eps_[static_cast<std::size_t>(component)];
}

/**
 * \brief The iterate along one component, writable (initial conditions).
 *
 * Parameter documentation lives on the declaration in MechanicsCell.h.
 */
Field<double>& MechanicsCell::strain(int component) {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::strain: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component strain vector (TFEL order)");
  }
  return eps_[static_cast<std::size_t>(component)];
}

const Field<double>& MechanicsCell::stress(int component) const {
  if (component < 0 || component >= kSymComponents) {
    throw std::invalid_argument(
        "MechanicsCell::stress: component out of range for a " +
        std::to_string(kSymComponents) +
        "-component stress vector (TFEL order)");
  }
  return sigma_[static_cast<std::size_t>(component)];
}

/**
 * \brief Evaluate the law and assemble the real-space polarisation
 *        `tau_a = sigma_a - (lambda0 tr(eps) dnorm_a + 2 mu0 eps_a)`.
 *
 * The constitutive evaluation goes through the seam (`LocalLaw::stress`), so
 * this helper is law-agnostic: the built-in isotropic law and any MGIS or
 * test-local implementation plug in here. The `C0 : eps` tail itself is
 * `assembleTauImpl<Exec>()` -- the SAME kernel the Newton driver calls, so
 * the fixed-point and Newton paths cannot drift in the C0 bookkeeping. It is
 * pointwise and uses the TFEL true-shear convention: the trace term carries
 * `dnorm == 1` for the three normal components only, and the shear
 * components keep the `2 mu0 eps_a` factor with no trace contribution. The
 * trace is computed inside the kernel from the three normal strain fields:
 * the frozen header carries no spare trace buffer, and one pass per
 * component is M4's shape.
 */
void MechanicsCell::assemblePolarisation() {
  // A law refuses per-voxel data (a non-finite strain is a rank-local bad
  // datum), so the call is coordinated BEFORE the next collective: the
  // forward FFT in runFftPair would otherwise strand this rank's peers
  // (the 2026-11-09 audit, A03).
  core::collectiveGuard(mpi_comm_, "MechanicsCell::assemblePolarisation",
                         [&] { law_->stress(eps_, sigma_); });
  detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
    assembleTauImpl<typename decltype(tag)::type>(lambda0_, mu0_, eps_,
                                                    sigma_, tau_);
  });
}

/**
 * \brief Apply the Green operator directly into the iterate's spectral
 *        buffer and pin the k = 0 mode to the applied load.
 *
 * `applyOperator` zeroes `k = 0` itself (the symbols divide by |k|^2), so
 * the injection comes AFTER it: that ordering is what makes `<eps> = E`
 * exact (the `m5.mean_strain` check). The unique rank owning global mode
 * (0,0,0) writes `Ntot * E` into every component.
 */
void MechanicsCell::applyOperatorWithEMode() {
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  const auto origin = fft_->spectralOrigin();
  green_op_->applyOperator(tau_hat_, eps_hat_);
  if (origin == std::array{0, 0, 0} && sx_ > 0 && sy_ > 0 && sz_ > 0) {
    for (int a = 0; a < kSymComponents; ++a) {
      const auto idx = static_cast<std::size_t>(a);
      detail::FieldOps::setDc(eps_hat_[idx], ntot * E_cur_[idx]);
    }
  }
}

/**
 * \brief The forward half of the per-iteration FFT pair: `tau_hat =
 *        FFT(tau)` for all six components.
 *
 * The inverse half is driven by solve(), which chooses its destination (the
 * iterate directly, or the Anderson candidate `g`) and re-establishes the
 * eps/eps_hat invariant afterwards. The real `tau_` fields go straight into
 * `forward` (docs/DESIGN_R2C.md D3).
 */
void MechanicsCell::runFftPair() {
  forwardSix(*fft_, tau_, tau_hat_);
}

/**
 * \brief Recompute the six mean stresses and strains from the final iterate.
 *
 * Both are GLOBAL reductions (house rule 8). `meanStress(a)` is the
 * effective-stiffness column entry `C*_{a,(kl)}` of the applied unit load,
 * and `meanStrain(a)` must equal `E_[a]` to roundoff at the fixed point
 * (the `m5.mean_strain` check reads it).
 */
void MechanicsCell::computeMeans() {
  const double ntot = static_cast<double>(Nx_) * static_cast<double>(Ny_) *
                      static_cast<double>(Nz_);
  std::array<double, 2 * kSymComponents> packed{};
  detail::dispatchExec(execOf(fft_->residency()), [&](auto tag) {
    sumFieldsImpl<typename decltype(tag)::type, 2 * kSymComponents>(
        sigma_, &eps_, packed.data());
  });
  MPI_Allreduce(MPI_IN_PLACE, packed.data(), 2 * kSymComponents, MPI_DOUBLE,
                MPI_SUM, core::toMpiComm(mpi_comm_));
  for (int a = 0; a < kSymComponents; ++a) {
    mean_stress_[static_cast<std::size_t>(a)] =
        packed[static_cast<std::size_t>(a)] / ntot;
    mean_strain_[static_cast<std::size_t>(a)] =
        packed[static_cast<std::size_t>(kSymComponents + a)] / ntot;
    E_cur_[static_cast<std::size_t>(a)] =
        mean_strain_[static_cast<std::size_t>(a)];
  }
}

}  // namespace mechanics
}  // namespace homogenization
}  // namespace alouette
