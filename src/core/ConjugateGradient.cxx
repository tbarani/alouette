// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file ConjugateGradient.cxx
 * \brief Distributed weighted preconditioned conjugate gradient implementation.
 * \author Tommaso Barani
 */
#include "alouette/core/ConjugateGradient.h"

#include "MpiComm.h"

#include <algorithm>
#include <cmath>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace alouette::core {
namespace {

double weighted_dot(std::span<const double> a, std::span<const double> b,
                    double weight, MPI_Comm comm) {
  double local = 0.0;
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    local += a[i] * b[i];
  }
  local *= weight;
  double global = 0.0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm);
  return global;
}

std::pair<double, double> weighted_dot2(std::span<const double> a,
                                        std::span<const double> b,
                                        std::span<const double> c,
                                        std::span<const double> d,
                                        double weight, MPI_Comm comm) {
  double local[2] = {0.0, 0.0};
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    local[0] += a[i] * b[i];
    local[1] += c[i] * d[i];
  }
  local[0] *= weight;
  local[1] *= weight;
  double global[2] = {0.0, 0.0};
  MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, comm);
  return {global[0], global[1]};
}

}  // namespace

void PcgWorkspace::resize(std::size_t n) {
  r.resize(n);
  z.resize(n);
  p.resize(n);
  ap.resize(n);
}

PcgStats preconditioned_cg(const PcgAction& apply,
                           const PcgAction& precondition,
                           std::span<const double> rhs,
                           std::span<double> x,
                           void* mpi_comm,
                           const PcgParams& params,
                           PcgWorkspace* workspace) {
  const char* label = params.label != nullptr ? params.label : "PCG";
  if (rhs.size() != x.size()) {
    throw std::invalid_argument(std::string(label) + ": rhs and x sizes differ");
  }
  if (mpi_comm == nullptr) {
    throw std::invalid_argument(std::string(label) + ": null mpi_comm");
  }
  if (params.max_iter < 1 || !std::isfinite(params.rtol) || params.rtol < 0.0 ||
      !std::isfinite(params.atol) || params.atol < 0.0 ||
      !std::isfinite(params.weight) || params.weight <= 0.0) {
    throw std::invalid_argument(std::string(label) + ": invalid PCG parameters");
  }

  const std::size_t n = rhs.size();
  PcgWorkspace local_ws;
  PcgWorkspace& ws = workspace != nullptr ? *workspace : local_ws;
  ws.resize(n);

  MPI_Comm comm = to_mpi_comm(mpi_comm);
  if (params.zero_initial_guess) {
    std::fill(x.begin(), x.end(), 0.0);
    std::copy(rhs.begin(), rhs.end(), ws.r.begin());
  } else {
    apply(x, ws.ap);
    for (std::size_t i = 0; i < n; ++i) {
      ws.r[i] = rhs[i] - ws.ap[i];
    }
  }

  double rhs_norm = 0.0;
  double r_norm = 0.0;
  double rz = 0.0;
  double stop = 0.0;

  if (params.check_initial_residual) {
    if (params.zero_initial_guess) {
      const double bb = weighted_dot(rhs, rhs, params.weight, comm);
      rhs_norm = std::sqrt(std::max(bb, 0.0));
      r_norm = rhs_norm;
    } else {
      const auto [bb, rr] = weighted_dot2(rhs, rhs, ws.r, ws.r, params.weight, comm);
      rhs_norm = std::sqrt(std::max(bb, 0.0));
      r_norm = std::sqrt(std::max(rr, 0.0));
    }
    stop = params.atol + params.rtol * rhs_norm;
    if (!std::isfinite(rhs_norm) || !std::isfinite(r_norm) || !std::isfinite(stop)) {
      throw std::runtime_error(std::string(label) + ": non-finite initial residual norm");
    }
    if (r_norm <= stop) {
      return PcgStats{0, r_norm, rhs_norm, true, false};
    }
    precondition(ws.r, ws.z);
    std::copy(ws.z.begin(), ws.z.end(), ws.p.begin());
    rz = weighted_dot(ws.r, ws.z, params.weight, comm);
    if (!std::isfinite(rz) || rz <= 0.0) {
      if (params.throw_on_breakdown) {
        throw std::runtime_error(std::string(label) + ": non-positive/non-finite r.P^-1.r");
      }
      return PcgStats{0, r_norm, rhs_norm, false, false};
    }
  } else {
    precondition(ws.r, ws.z);
    std::copy(ws.z.begin(), ws.z.end(), ws.p.begin());
    const auto [bb, rz0] = weighted_dot2(rhs, rhs, ws.r, ws.z, params.weight, comm);
    rhs_norm = std::sqrt(std::max(bb, 0.0));
    r_norm = params.zero_initial_guess
                 ? rhs_norm
                 : std::sqrt(std::max(weighted_dot(ws.r, ws.r, params.weight, comm), 0.0));
    stop = params.atol + params.rtol * rhs_norm;
    if (!std::isfinite(rhs_norm) || !std::isfinite(r_norm) || !std::isfinite(rz0) ||
        !std::isfinite(stop)) {
      throw std::runtime_error(std::string(label) + ": non-finite packed initial inner product");
    }
    if (rhs_norm == 0.0 || (stop > 0.0 && r_norm <= stop)) {
      return PcgStats{0, r_norm, rhs_norm, true, false};
    }
    rz = rz0;
    if (!(rz > 0.0)) {
      if (params.throw_on_breakdown) {
        throw std::runtime_error(std::string(label) + ": non-positive r.P^-1.r");
      }
      return PcgStats{0, r_norm, rhs_norm, false, false};
    }
  }

  for (int it = 1; it <= params.max_iter; ++it) {
    apply(ws.p, ws.ap);
    const double pap = weighted_dot(ws.p, ws.ap, params.weight, comm);
    if (!std::isfinite(pap) || pap <= 0.0) {
      if (params.throw_on_breakdown) {
        throw std::runtime_error(std::string(label) + ": PCG breakdown, p.Ap = " +
                                 std::to_string(pap) + " at iteration " + std::to_string(it));
      }
      return PcgStats{it, r_norm, rhs_norm, false, it == params.max_iter && rhs_norm > 0.0};
    }

    const double alpha = rz / pap;
    for (std::size_t i = 0; i < n; ++i) {
      x[i] += alpha * ws.p[i];
      ws.r[i] -= alpha * ws.ap[i];
    }

    precondition(ws.r, ws.z);
    const auto [rr, rz_new] = weighted_dot2(ws.r, ws.r, ws.r, ws.z, params.weight, comm);
    r_norm = std::sqrt(std::max(rr, 0.0));
    if (!std::isfinite(r_norm) || !std::isfinite(rz_new)) {
      if (params.throw_on_breakdown) {
        throw std::runtime_error(std::string(label) + ": non-finite residual at iteration " +
                                 std::to_string(it));
      }
      return PcgStats{it, r_norm, rhs_norm, false, it == params.max_iter && rhs_norm > 0.0};
    }

    if (r_norm <= stop) {
      if (!params.verify_true_residual) {
        return PcgStats{it, r_norm, rhs_norm, true, false};
      }
      apply(x, ws.ap);
      for (std::size_t i = 0; i < n; ++i) {
        ws.r[i] = rhs[i] - ws.ap[i];
      }
      const double true_res = std::sqrt(std::max(weighted_dot(ws.r, ws.r, params.weight, comm), 0.0));
      if (!std::isfinite(true_res)) {
        throw std::runtime_error(std::string(label) + ": non-finite true residual");
      }
      r_norm = true_res;
      if (true_res <= stop) {
        return PcgStats{it, true_res, rhs_norm, true, false};
      }
      precondition(ws.r, ws.z);
      std::copy(ws.z.begin(), ws.z.end(), ws.p.begin());
      rz = weighted_dot(ws.r, ws.z, params.weight, comm);
      if (!std::isfinite(rz) || rz <= 0.0) {
        if (params.throw_on_breakdown) {
          throw std::runtime_error(std::string(label) + ": non-positive r.P^-1.r after restart");
        }
        return PcgStats{it, r_norm, rhs_norm, false, it == params.max_iter && rhs_norm > 0.0};
      }
      continue;
    }

    if (!(rz_new > 0.0)) {
      if (params.throw_on_breakdown) {
        throw std::runtime_error(std::string(label) + ": non-positive r.P^-1.r at iteration " +
                                 std::to_string(it));
      }
      return PcgStats{it, r_norm, rhs_norm, false, it == params.max_iter && rhs_norm > 0.0};
    }

    const double beta = rz_new / rz;
    for (std::size_t i = 0; i < n; ++i) {
      ws.p[i] = ws.z[i] + beta * ws.p[i];
    }
    rz = rz_new;
  }

  if (params.throw_on_cap) {
    throw std::runtime_error(std::string(label) + ": PCG exhausted max_iter = " +
                             std::to_string(params.max_iter) + " with ||r||_w = " +
                             std::to_string(r_norm) + " against stop = " + std::to_string(stop) +
                             " (||rhs||_w = " + std::to_string(rhs_norm) + ")");
  }
  return PcgStats{params.max_iter, r_norm, rhs_norm, false, rhs_norm > 0.0};
}

}  // namespace alouette::core
