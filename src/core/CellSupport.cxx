// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file CellSupport.cxx
 * \brief The physics-free cell-driver plumbing (the M4 scalar ThermalCell
 *        and the M5 tensor MechanicsCell): the implementation.
 * \author Tommaso Barani
 *
 * The contract and its rationale are in CellSupport.h. What matters at THIS
 * level is that these bodies are not new code: each one is the pre-refactor
 * `src/thermal/ThermalCell.cxx` pattern moved, operation for operation.
 *
 * - `global_mean_product` is `global_mean_currents`' per-axis body: the
 *   k, then j, then i accumulation order, the `a * b` product and the
 *   division by `ntot` as written, and ONE `MPI_Allreduce` per quantity.
 * - `global_minmax` is the constructor's lambda0 block: the +/-infinity
 *   seeds, the strict `<` / `>` comparisons, the `MPI_MIN` / `MPI_MAX`
 *   pair of reductions.
 * - `embed_real` is the real->complex embedding loop shared by the four
 *   ThermalCell sites (`set_applied_gradient`, `solve`'s defensive
 *   re-transform, the Anderson re-transform, `run_fft_pair`).
 * - `inject_mean_mode` is the E-mode injection tail of
 *   `apply_operator_with_E_mode`.
 * - `unit_load_index` is `set_applied_gradient`'s validation loop.
 *
 * THE BIT-IDENTITY CONTRACT is why the shape is preserved so literally:
 * `thermal/` is closed and pinned by 14 green m4 gates with byte-cross-
 * validated gold values, and the refactor that introduced these helpers
 * had to reproduce every printed number (the pre-refactor baseline
 * `/tmp/opencode/m4_before.txt` was captured and diffed line by line).
 * A "harmless" fuse, reorder or early exit here is a different
 * floating-point sum and would show up in that diff -- deliberately.
 *
 * The communicator arrives as the house's opaque `void*` and is cast back
 * to `MPI_Comm` inside each reduction: the sanctioned
 * `MPI_Comm` <-> `void*` boundary (Runtime::mpi_comm, core::Anderson), so
 * `mpi.h` stays out of every public header. The helpers trust the caller's
 * communicator (they do not re-check for null): `ThermalCell` refuses a
 * null one at construction, where the context to name the failure exists.
 *
 * House rule 8 applies throughout: the local sums are plain serial loops
 * (a Kokkos parallel loop would race on the accumulator) and every
 * reduction is a single global `MPI_Allreduce`, never a per-rank sum. The
 * two purely pointwise operations (`embed_real`, `inject_mean_mode`) keep
 * the original sites' `Runtime::for_each_3d`: every cell writes only
 * itself, so the parallel iteration order cannot change a value.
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
 * \brief Embed a real slab into complex storage (real part, zero imaginary
 *        part).
 *
 * The caller runs the forward transform afterwards; the backend therefore
 * stays at the call site and this module stays FFT-free
 * (CellSupport.h).
 */
void embed_real(const Field<double>& src, Field<std::complex<double>>& dst) {
  if (src.extent(0) != dst.extent(0) || src.extent(1) != dst.extent(1) ||
      src.extent(2) != dst.extent(2)) {
    throw std::invalid_argument(
        "cell::embed_real: src and dst must have the same extents");
  }
  const int nx = src.extent(0);
  const int ny = src.extent(1);
  const int nz = src.extent(2);
  Runtime::for_each_3d(nx, ny, nz, [&src, &dst](Index3D c) {
    dst.host(c.i, c.j, c.k) =
        std::complex<double>(src.host(c.i, c.j, c.k), 0.0);
  });
}

/**
 * \brief Pin the applied-mean mode: the unique rank owning global mode
 *        (0,0,0) sets each component's DC value to `ntot * means[a]`.
 *
 * Outside the ownership test this is a deliberate no-op: every rank calls
 * it (it sits on the per-iteration path), only one acts. The caller has
 * already applied the Green operator, whose k = 0 symbols are zero; this
 * ordering is what makes `<eps> = E` exact (the `m4.mean_gradient` gate).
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
