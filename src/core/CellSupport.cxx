// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellSupport.cxx
 * \brief The physics-free cell-driver plumbing (the M4 scalar ThermalCell
 *        and the M5 tensor MechanicsCell): the implementation.
 * \author Tommaso Barani
 */
#include "alouette/core/CellSupport.h"

#include <mpi.h>

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace alouette {
namespace core {
namespace cell {

/**
 * \brief Pin the applied-mean mode: the unique rank owning global mode
 *        (0,0,0) sets each component's DC value to `ntot * means[a]`.
 *
 * Outside the ownership test this is a deliberate no-op: every rank calls
 * it (it sits on the per-iteration path), only one acts. The caller has
 * already applied the Green operator, whose k = 0 symbols are zero; this
 * ordering is what makes `<eps> = E` exact (the `m4.mean_gradient` check).
 */
void inject_mean_mode(const std::array<int, 3>& low,
                      std::vector<Field<std::complex<double>>>& hat,
                      const double* means, int n, double ntot) {
  if (low[0] == 0 && low[1] == 0 && low[2] == 0) {
    for (int a = 0; a < n; ++a) {
      hat[static_cast<std::size_t>(a)].host(0, 0, 0) =
          std::complex<double>(ntot * means[a], 0.0);
    }
  }
}

/**
 * \brief The global mean of a real slab field: one serial local sum, one
 *        `MPI_Allreduce`.
 */
double global_mean(const Field<double>& f, void* mpi_comm, double ntot) {
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  double local = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local += f.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total / ntot;
}

/**
 * \brief The global mean of a pointwise product: `<a * b>`.
 *
 * The accumulation order (k, then j, then i) is the original ThermalCell
 * order and is part of the bit-identity contract (CellSupport.h): the
 * floating-point sum must come out to the same last bit, so this loop is
 * not to be restructured.
 */
double global_mean_product(const Field<double>& a, const Field<double>& b,
                           void* mpi_comm, double ntot) {
  if (a.extent(0) != b.extent(0) || a.extent(1) != b.extent(1) ||
      a.extent(2) != b.extent(2)) {
    throw std::invalid_argument(
        "cell::global_mean_product: the two fields must have the same "
        "extents");
  }
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  const int nx = a.extent(0);
  const int ny = a.extent(1);
  const int nz = a.extent(2);
  double local = 0.0;
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        local += a.host(i, j, k) * b.host(i, j, k);
      }
    }
  }
  double total = 0.0;
  MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  return total / ntot;
}

/**
 * \brief The global (min, max) of a real slab field: two serial local
 *        extrema, then one reduction each (`MPI_MIN`, `MPI_MAX`).
 *
 * Both extents are GLOBAL: the reference-medium midpoint built from them
 * must be the same number on every rank, or the "one operator" the fixed
 * point is defined by stops being one operator.
 */
std::array<double, 2> global_minmax(const Field<double>& f, void* mpi_comm) {
  MPI_Comm comm = reinterpret_cast<MPI_Comm>(mpi_comm);
  const int nx = f.extent(0);
  const int ny = f.extent(1);
  const int nz = f.extent(2);
  double local_min = std::numeric_limits<double>::infinity();
  double local_max = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < nz; ++k) {
    for (int j = 0; j < ny; ++j) {
      for (int i = 0; i < nx; ++i) {
        const double v = f.host(i, j, k);
        if (v < local_min) {
          local_min = v;
        }
        if (v > local_max) {
          local_max = v;
        }
      }
    }
  }
  double min_global = 0.0;
  double max_global = 0.0;
  MPI_Allreduce(&local_min, &min_global, 1, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(&local_max, &max_global, 1, MPI_DOUBLE, MPI_MAX, comm);
  return {min_global, max_global};
}

/**
 * \brief Validate a unit load and return its component index.
 *
 * The refusals are exact-value comparisons on purpose (`== 1.0`,
 * `!= 0.0`): a load is a user's declaration, not a computed number, and a
 * near-1 component silently normalized here would hide the caller's
 * mistake. Both drivers are v1 unit-load only (CellSupport.h).
 */
int unit_load_index(const double* E, int n, const std::string& what) {
  int loaded = -1;
  int n_ones = 0;
  for (int a = 0; a < n; ++a) {
    if (E[a] == 1.0) {
      ++n_ones;
      loaded = a;
    } else if (E[a] != 0.0) {
      throw std::invalid_argument(
          what + ": v1 accepts unit loads only (exactly one component 1.0, "
                 "the others 0.0)");
    }
  }
  if (n_ones != 1) {
    throw std::invalid_argument(
        what + ": v1 accepts unit loads only (exactly one component 1.0, "
               "the others 0.0)");
  }
  return loaded;
}

}  // namespace cell
}  // namespace core
}  // namespace alouette
