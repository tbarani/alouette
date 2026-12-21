// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file solver.cxx
 * \brief The `alouette.Solver` binding: wraps StabilizedSemiImplicit
 *        and exposes the full driver surface to Python.
 * \author Tommaso Barani
 */
#include "alouette/core/Collective.h"
#include "alouette/core/Field.h"
#include "alouette/core/SpectralGrid.h"
#include "alouette/models/Model.h"
#include "alouette/time/StabilizedSemiImplicit.h"
#include "alouette/time/AdamsBashforthMoulton.h"

#include "bindings.h"
#include "../core/MpiComm.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <mpi.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace alouette {
namespace python {

namespace {

// ---- field views ---------------------------------------------------------
//
// The solver's field storage is LayoutLeft, shape (Nz, Ny, Nx) C-order,
// offset i + Nx*(j + Ny*k). The numpy view wraps it with the same shape
// and C-order strides (which is the default when the shape is given and
// no strides are specified). The base object is the PySolver*, so the
// view keeps the solver alive.

/**
 * \brief Wrap a solver's field as a zero-copy numpy array.
 * \param solver The Python solver wrapper.
 * \param a Field index in the model's layout.
 * \return A numpy array of shape (Nz, Ny, Nx) dtype float64, sharing
 *         memory with the solver's field.
 */
py::array_t<double> field_view(PySolver& solver, int a) {
  if (a < 0 || a >= solver.solver().n_fields()) {
    throw std::out_of_range(
        "Solver.field: index " + std::to_string(a) + " out of range [0, " +
        std::to_string(solver.solver().n_fields()) + ")");
  }
  auto& f = solver.solver().field(a);
  if (f.residency() == FieldResidency::Cuda) {
    throw std::runtime_error(
        "Solver.field: a live numpy view exposes Host storage only; a CUDA "
        "solver has no device-pointer view. Use snapshot(a) for an owned "
        "copy, set_field(a, u) / set_field_local(a, u) to write.");
  }
  const std::array<int, 3> shape = f.shape3();
  // C-order (default): shape (Nz, Ny, Nx), element strides (1, Nx, Nx*Ny).
  // This is exactly the storage layout (LayoutLeft, i + Nx*(j + Ny*k)),
  // so no copy is needed.
  return py::array_t<double>({shape[2], shape[1], shape[0]}, f.host_data(),
                             py::cast(solver));
}

/**
 * \brief Owned snapshot of one field, valid on Host and CUDA.
 *
 * Host keeps its zero-copy field() view; this is the CUDA-safe read path and
 * also the explicit-copy path for callers that want an array independent of
 * the solver. The result owns its memory: mutating it cannot change solver
 * state.
 *
 * \param solver The Python solver wrapper.
 * \param a Field index; validated collectively so one rank's bad index cannot
 *          strand its peers at the next collective.
 * \return Owned C-contiguous (Nz, Ny, Nx) float64 array.
 */
py::array_t<double> snapshot_field(PySolver& solver, int a) {
  void* const opaque = solver.solver().mpi_comm();
  alouette::core::collective_guard(opaque, "", [&] {
    if (a < 0 || a >= solver.solver().n_fields()) {
      throw std::out_of_range(
          "Solver.snapshot: index " + std::to_string(a) + " out of range [0, " +
          std::to_string(solver.solver().n_fields()) + ")");
    }
  });
  const auto& f = solver.solver().field(a);
  const std::array<int, 3> shape = f.shape3();
  py::array_t<double> out({shape[2], shape[1], shape[0]});
  if (f.residency() == FieldResidency::Cuda) {
    auto lease = f.read_host();
    std::memcpy(out.mutable_data(), lease.values().data(),
                static_cast<std::size_t>(out.size()) * sizeof(double));
  } else {
    std::memcpy(out.mutable_data(), f.host_data(),
                static_cast<std::size_t>(out.size()) * sizeof(double));
  }
  return out;
}

// ---- transfer layer ------------------------------------------------------

/**
 * \brief The collective gather: every rank sends its box, rank 0 gets the
 *        global array.
 *
 * The partition is published once with MPI_Allgather and validated on every
 * rank before the root allocates or any payload moves. When total global cells
 * fit in an MPI int count, MPI_Gatherv is used: directly into the output array
 * when all non-empty slabs are contiguous in C-order (e.g. 2D and 1D z-slab
 * 3D runs), or into a packed staging buffer unpacked via copy_box otherwise.
 * Larger grids fall back to serialized MPI_Send/MPI_Recv (tag 1).
 *
 * Non-rank-0 ranks return None.
 *
 * \param solver The Python solver wrapper.
 * \param a Field index in the model's layout.
 * \return Global (Nz, Ny, Nx) float64 array on rank 0, None on other ranks.
 */
py::object gather_field(PySolver& solver, int a) {
  // The solver's own communicator, not a fresh world lookup: a solver built
  // on a subcommunicator must gather over that communicator.
  void* const opaque = solver.solver().mpi_comm();
  MPI_Comm comm = alouette::core::to_mpi_comm(opaque);
  int rank = 0, np = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &np);

  // Coordinate the index BEFORE any collective or point-to-point traffic.
  alouette::core::collective_guard(opaque, "", [&] {
    if (a < 0 || a >= solver.solver().n_fields()) {
      throw std::out_of_range(
          "Solver.gather: index " + std::to_string(a) + " out of range [0, " +
          std::to_string(solver.solver().n_fields()) + ")");
    }
  });

  const alouette::SpectralGrid& g = solver.grid();
  const auto& f = solver.solver().field(a);
  // Device state is staged into a Host buffer for the payload;
  // Host keeps the direct pointer (no copy).
  const std::array<int, 3> shape3 = f.shape3();
  std::optional<Field<double>> staged;
  const double* send_ptr = nullptr;
  if (f.residency() == FieldResidency::Device) {
    staged.emplace("gather staging", shape3[0], shape3[1], shape3[2]);
    staged->copy_from(f);
    send_ptr = staged->host_data();
  } else {
    send_ptr = f.host_data();
  }
  const int lnx = shape3[0];
  const int lny = shape3[1];
  const int lnz = shape3[2];
  const int gnx = g.Nx;
  const int gny = g.Ny;
  const int gnz = g.Nz;

  // Publish every box once, then validate the partition on EVERY rank before
  // the root allocates or any payload moves. The headers are the solver's
  // own decomposition, so this is a corruption/refusal guard, not a
  // user-supplied layout.
  std::vector<int> headers(static_cast<std::size_t>(np) * 6);
  const int local_header[6] = {g.ox0, g.oy0, g.oz0, lnx, lny, lnz};
  MPI_Allgather(local_header, 6, MPI_INT, headers.data(), 6, MPI_INT, comm);
  long long total_cells = 0;
  bool all_contiguous_in_c_order = true;
  alouette::core::collective_guard(opaque, "Solver.gather partition", [&] {
    long long cells = 0;
    bool contiguous = true;
    for (int r = 0; r < np; ++r) {
      const int* h = &headers[static_cast<std::size_t>(r) * 6];
      if (h[0] < 0 || h[1] < 0 || h[2] < 0 || h[3] < 0 || h[4] < 0 ||
          h[5] < 0 ||
          static_cast<long long>(h[0]) + h[3] > gnx ||
          static_cast<long long>(h[1]) + h[4] > gny ||
          static_cast<long long>(h[2]) + h[5] > gnz) {
        throw std::runtime_error("a slab header lies outside the global grid");
      }
      const long long slab = static_cast<long long>(h[3]) * h[4] * h[5];
      if (slab > std::numeric_limits<int>::max()) {
        throw std::runtime_error("a slab exceeds the MPI int count range");
      }
      if (slab > 0 && !(h[0] == 0 && h[3] == gnx && h[4] == gny)) {
        contiguous = false;
      }
      cells += slab;
    }
    if (cells != static_cast<long long>(gnx) * gny * gnz) {
      throw std::runtime_error(
          "the slab partition does not cover the global grid");
    }
    total_cells = cells;
    all_contiguous_in_c_order = contiguous;
  });

  const bool use_gatherv = total_cells <= std::numeric_limits<int>::max();

  // Root allocates BEFORE any collective/point-to-point payload transfer. A
  // failure is reduced so every rank throws instead of stranding peers.
  py::array_t<double> global;
  std::vector<double> recv_buf;
  std::vector<int> counts;
  std::vector<int> displs;
  bool alloc_ok = true;
  std::string alloc_error;
  if (rank == 0) {
    try {
      global = py::array_t<double>({gnz, gny, gnx});
      if (use_gatherv) {
        if (!all_contiguous_in_c_order && total_cells > 0) {
          recv_buf.resize(static_cast<std::size_t>(total_cells));
        }
        counts.resize(static_cast<std::size_t>(np));
        displs.resize(static_cast<std::size_t>(np));
        long long running_displ = 0;
        for (int r = 0; r < np; ++r) {
          const int* h = &headers[static_cast<std::size_t>(r) * 6];
          const int slab_r =
              static_cast<int>(static_cast<long long>(h[3]) * h[4] * h[5]);
          counts[static_cast<std::size_t>(r)] = slab_r;
          if (all_contiguous_in_c_order) {
            displs[static_cast<std::size_t>(r)] =
                slab_r == 0
                    ? 0
                    : static_cast<int>(static_cast<long long>(h[2]) * gny * gnx +
                                       static_cast<long long>(h[1]) * gnx);
          } else {
            displs[static_cast<std::size_t>(r)] =
                static_cast<int>(running_displ);
            running_displ += slab_r;
          }
        }
      }
    } catch (const std::exception& error) {
      alloc_ok = false;
      alloc_error = error.what();
    }
  }
  const std::string failure =
      alouette::core::collective_failure(alloc_ok, alloc_error, opaque);
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }

  // The partition guard above proved this slab fits MPI's int count.
  const int sendcount = static_cast<int>(f.size());
  if (use_gatherv) {
    double* recv_ptr = nullptr;
    if (rank == 0) {
      recv_ptr = all_contiguous_in_c_order ? global.mutable_data()
                                           : recv_buf.data();
    }
    MPI_Gatherv(sendcount == 0 ? nullptr : send_ptr, sendcount, MPI_DOUBLE,
                recv_ptr, rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr, MPI_DOUBLE, 0, comm);
    if (rank != 0) {
      return py::none();
    }
    if (all_contiguous_in_c_order) {
      return py::object(std::move(global));
    }
  } else if (rank != 0) {
    if (sendcount > 0) {
      MPI_Send(send_ptr, sendcount, MPI_DOUBLE, 0, 1, comm);
    }
    return py::none();
  }

  auto g_mut = global.mutable_unchecked<3>();
  auto copy_box = [&](const double* src, int ox, int oy, int oz, int nx,
                      int ny, int nz) {
    for (int k = 0; k < nz; ++k) {
      for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
          g_mut(oz + k, oy + j, ox + i) =
              src[static_cast<std::size_t>(i) +
                  static_cast<std::size_t>(nx) *
                      (static_cast<std::size_t>(j) +
                       static_cast<std::size_t>(ny) *
                           static_cast<std::size_t>(k))];
        }
      }
    }
  };

  if (use_gatherv) {
    for (int r = 0; r < np; ++r) {
      if (counts[static_cast<std::size_t>(r)] == 0) {
        continue;
      }
      const int* h = &headers[static_cast<std::size_t>(r) * 6];
      copy_box(recv_buf.data() + displs[static_cast<std::size_t>(r)], h[0],
               h[1], h[2], h[3], h[4], h[5]);
    }
    return py::object(std::move(global));
  }

  if (sendcount > 0) {
    copy_box(send_ptr, g.ox0, g.oy0, g.oz0, lnx, lny, lnz);
  }
  std::vector<double> buf;
  for (int r = 1; r < np; ++r) {
    const int* h = &headers[static_cast<std::size_t>(r) * 6];
    const std::size_t count =
        static_cast<std::size_t>(h[3]) * h[4] * h[5];
    if (count == 0) {
      continue;
    }
    buf.resize(count);
    MPI_Recv(buf.data(), static_cast<int>(count), MPI_DOUBLE, r, 1, comm,
             MPI_STATUS_IGNORE);
    copy_box(buf.data(), h[0], h[1], h[2], h[3], h[4], h[5]);
  }
  return py::object(std::move(global));
}

/**
 * \brief Scatter a global array into the solver's local slab.
 *
 * The caller passes the SAME global array on every rank, shaped
 * (Nz, Ny, Nx) -- the SAME convention as field() and gather(), so
 * `set_field(a, gather(a))` round-trips and `set_field(a, field(a))`
 * is meaningful at np=1. It also matches the checkpoint datasets
 * (global shape (nz, ny, nx), C order). Each rank copies its own box
 * out of it using the solver's grid offsets. No communication.
 *
 * Shape checked on every rank; a mismatch refuses with both shapes
 * named. (The convention was (Nx, Ny, Nz) in the first revision and
 * was inconsistent with the view: a round trip through gather() could
 * not be passed back to set_field(). Caught by the fixer for the third
 * check before any test depended on it.)
 *
 * The ndim check is FIRST, before any shape component is read
 * (F10 of the 2026-10-18 audit): shape(0..2) on a 0-D/1-D/2-D
 * array accesses axes that do not exist (on pybind11 3.x a deterministic
 * IndexError, on older versions a garbage read), and a 4-D input whose
 * first three axes equal the grid used to slip past the shape check and
 * die inside unchecked<3>(). A refused scatter leaves the field
 * untouched: nothing below the check is reached.
 */
void set_field(PySolver& solver, int a, py::array_t<double> u) {
  // The replicated-global convention means every rank supplies the same array,
  // but a rank that does not must still refuse uniformly before the next
  // collective. collective_failure reduces the first failing rank's message;
  // the exception KIND stays the value-shaped one (invalid_argument /
  // out_of_range), so the M8 exception mapping is preserved at np=1 too.
  void* const opaque = solver.solver().mpi_comm();
  const alouette::SpectralGrid& g = solver.grid();
  int failure_kind = 0;  // 0 ok, 1 invalid_argument, 2 out_of_range
  std::string why;
  if (u.ndim() != 3) {
    failure_kind = 1;
    why = "Solver.set_field: expected a 3-D array (Nz, Ny, Nx); got a " +
          std::to_string(u.ndim()) + "-D array";
  } else if (a < 0 || a >= solver.solver().n_fields()) {
    failure_kind = 2;
    why = "Solver.set_field: index " + std::to_string(a) + " out of range";
  } else {
    const std::array<int, 3> global_shape = {g.Nz, g.Ny, g.Nx};
    const std::array<int, 3> given_shape = {
        static_cast<int>(u.shape(0)),
        static_cast<int>(u.shape(1)),
        static_cast<int>(u.shape(2))};
    if (given_shape[0] != global_shape[0] ||
        given_shape[1] != global_shape[1] ||
        given_shape[2] != global_shape[2]) {
      failure_kind = 1;
      why = "Solver.set_field: array shape (" + std::to_string(given_shape[0]) +
            ", " + std::to_string(given_shape[1]) + ", " +
            std::to_string(given_shape[2]) + ") does not match the global grid "
            "shape (Nz, Ny, Nx) = (" + std::to_string(global_shape[0]) + ", " +
            std::to_string(global_shape[1]) + ", " +
            std::to_string(global_shape[2]) +
            "). The binding requires the SAME global array on every rank; "
            "refusing to truncate or resample.";
    }
  }
  const std::string refusal =
      alouette::core::collective_failure(failure_kind == 0, why, opaque);
  if (!refusal.empty()) {
    if (failure_kind == 2) throw std::out_of_range(refusal);
    throw std::invalid_argument(refusal);
  }
  // Accept any strided float64 array with the right shape; the
  // unchecked view handles the strides.
  auto src = u.unchecked<3>();
  auto& f = solver.solver().field(a);
  const int lnx = f.extent(0);
  const int lny = f.extent(1);
  const int lnz = f.extent(2);
  if (f.residency() == FieldResidency::Cuda) {
    // Transactional staging: fill the host edit, then commit uploads it.
    auto edit = f.overwrite_host();
    auto dst = edit.values();
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          dst[i + lnx * (j + lny * static_cast<std::size_t>(k))] =
              src(g.oz0 + k, g.oy0 + j, g.ox0 + i);
        }
      }
    }
    edit.commit();
    return;
  }
  auto* dst = f.host_data();
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        dst[i + lnx * (j + lny * static_cast<std::size_t>(k))] =
            src(g.oz0 + k, g.oy0 + j, g.ox0 + i);
      }
    }
  }
}

/**
 * \brief Scatter THIS rank's own slab into the solver.
 *
 * The local counterpart of `set_field`: the caller passes only its own
 * `(lnz, lny, lnx)` slab (the shape `field(a)` returns), so the global array
 * is not replicated on every rank. There is no communication in the copy,
 * but the index and shape are validated through `core::collective_guard`:
 * a rank-local bad index or shape must not unwind that rank while its peers
 * enter the next FFT/collective. A refusal is therefore a `RuntimeError`
 * naming the first failing rank, identical everywhere; the field is
 * untouched.
 *
 * \param solver The Python solver wrapper.
 * \param a      Field index in the model's layout.
 * \param u      This rank's local slab, shape (lnz, lny, lnx), float64.
 */
void set_field_local(PySolver& solver, int a, py::array_t<double> u) {
  void* const opaque = solver.solver().mpi_comm();
  alouette::core::collective_guard(opaque, "", [&] {
    if (u.ndim() != 3) {
      throw std::invalid_argument(
          "Solver.set_field_local: expected a 3-D local array (lnz, lny, "
          "lnx); got a " + std::to_string(u.ndim()) + "-D array");
    }
    if (a < 0 || a >= solver.solver().n_fields()) {
      throw std::out_of_range(
          "Solver.set_field_local: index " + std::to_string(a) +
          " out of range [0, " + std::to_string(solver.solver().n_fields()) +
          ")");
    }
    const auto& f = solver.solver().field(a);
    const std::array<int, 3> local = f.shape3();
    const std::array<int, 3> given = {
        static_cast<int>(u.shape(0)), static_cast<int>(u.shape(1)),
        static_cast<int>(u.shape(2))};
    if (given[0] != local[2] || given[1] != local[1] ||
        given[2] != local[0]) {
      throw std::invalid_argument(
          "Solver.set_field_local: array shape (" +
          std::to_string(given[0]) + ", " + std::to_string(given[1]) + ", " +
          std::to_string(given[2]) +
          ") does not match this rank's slab (lnz, lny, lnx) = (" +
          std::to_string(local[2]) + ", " + std::to_string(local[1]) + ", " +
          std::to_string(local[0]) +
          "). Use set_field for a global (Nz, Ny, Nx) array.");
    }
  });
  auto src = u.unchecked<3>();
  auto& f = solver.solver().field(a);
  const int lnx = f.extent(0);
  const int lny = f.extent(1);
  const int lnz = f.extent(2);
  if (f.residency() == FieldResidency::Cuda) {
    auto edit = f.overwrite_host();
    auto dst = edit.values();
    for (int k = 0; k < lnz; ++k) {
      for (int j = 0; j < lny; ++j) {
        for (int i = 0; i < lnx; ++i) {
          dst[i + lnx * (j + lny * static_cast<std::size_t>(k))] =
              src(k, j, i);
        }
      }
    }
    edit.commit();
    return;
  }
  auto* dst = f.host_data();
  for (int k = 0; k < lnz; ++k) {
    for (int j = 0; j < lny; ++j) {
      for (int i = 0; i < lnx; ++i) {
        dst[i + lnx * (j + lny * static_cast<std::size_t>(k))] =
            src(k, j, i);
      }
    }
  }
}

/**
 * \brief Convert the solver's source-derived workload report to a dict.
 *
 * The dict mirrors `alouette::SolverWorkload`: configuration facts, this
 * rank's decomposition, solver-owned bytes by category, and transform counts
 * per advance and per step. It is a preflight report, not a timing: the same
 * configuration produces the same values on every run.
 *
 * \param solver The Python solver wrapper.
 * \return A dict with `schema`, `schema_version`, the scalar facts, `bytes`,
 *         `transforms_per_advance`, `transforms_per_step` and `excluded`.
 */
py::dict workload_report_dict(const PySolver& solver) {
  const alouette::SolverWorkload report = solver.solver().workload_report();
  py::dict bytes;
  bytes["state_real"] = report.state_real_bytes;
  bytes["state_spectral"] = report.state_spectral_bytes;
  bytes["shared_spectral"] = report.shared_spectral_bytes;
  bytes["derivatives"] = report.derivative_bytes;
  bytes["flux"] = report.flux_bytes;
  bytes["scheme_history"] = report.scheme_history_bytes;
  bytes["total"] = report.total_bytes();

  py::dict transforms;
  transforms["state_forward"] = report.state_forward;
  transforms["band_limit_inverse"] = report.band_limit_inverse;
  transforms["nonlinear_forward"] = report.nonlinear_forward;
  transforms["state_inverse"] = report.state_inverse;
  transforms["derivative_inverse"] = report.derivative_inverse;
  transforms["flux_forward"] = report.flux_forward;
  transforms["source_forward"] = report.source_forward;
  transforms["total"] = report.transforms_per_advance();

  py::list excluded;
  for (const char* name : {"heffte_plan_and_workspace", "mpi_buffers",
                           "allocator_overhead",
                           "output_and_checkpoint_staging",
                           "model_owned_storage"}) {
    excluded.append(name);
  }

  py::dict result;
  result["schema"] = "alouette-solver-workload";
  result["schema_version"] = 1;
  result["scheme"] = report.scheme;
  result["execution"] = report.execution;
  py::dict separate;
  separate["state"] = report.state_payload_bytes;
  separate["cuda_fft_workspace"] = report.cuda_fft_workspace_bytes;
  separate["cuda_restart_host_staging"] = report.cuda_restart_host_staging_bytes;
  separate["cuda_restart_candidate"] = report.cuda_restart_candidate_bytes;
  result["separate_payload_bytes"] = separate;
  result["fields"] = report.n_fields;
  result["derivative_dim"] = report.derivative_dim;
  result["needs_gradients"] = report.needs_gradients;
  result["flux_fields"] = report.flux_fields;
  result["substeps"] = report.substeps;
  result["corrector_steps"] = report.corrector_steps;
  result["global_cells"] = report.global_cells;
  result["local_real_cells"] = report.local_real_cells;
  result["local_spectral_modes"] = report.local_spectral_modes;
  result["bytes"] = bytes;
  result["transforms_per_advance"] = transforms;
  result["transforms_per_step"] = report.transforms_per_step();
  result["excluded"] = excluded;
  return result;
}

/**
 * \brief Recover the mutable ABM scheme or refuse another integration scheme.
 * \param solver The base solver stored by the Python wrapper.
 * \return The mutable ABM scheme owned by the wrapper.
 * \throws std::runtime_error If the solver is not an ABM scheme.
 */
alouette::AdamsBashforthMoulton&
abm_ref(alouette::StabilizedSemiImplicit& solver) {
  auto* abm = dynamic_cast<alouette::AdamsBashforthMoulton*>(&solver);
  if (abm == nullptr) {
    throw std::runtime_error("Solver: ABM controls require scheme=\"abm\"");
  }
  return *abm;
}

/**
 * \brief Recover the const ABM scheme or refuse another integration scheme.
 * \param solver The base solver stored by the Python wrapper.
 * \return The const ABM scheme owned by the wrapper.
 * \throws std::runtime_error If the solver is not an ABM scheme.
 */
const alouette::AdamsBashforthMoulton&
abm_ref(const alouette::StabilizedSemiImplicit& solver) {
  const auto* abm =
      dynamic_cast<const alouette::AdamsBashforthMoulton*>(&solver);
  if (abm == nullptr) {
    throw std::runtime_error("Solver: ABM controls require scheme=\"abm\"");
  }
  return *abm;
}

}  // namespace

/**
 * \brief Recover a derived field from the model.
 *
 * Returns an OWNED numpy array (not a zero-copy view): the model writes
 * into a scratch Field that is local to this function, and the array
 * is a copy of the scratch contents. Zero-copy is impossible here
 * because the scratch field does not outlive this call. The copy is
 * cheap (one field per call) and matches the "mu" / "c" use case:
 * the caller reads it, typically writes it to a frame, and discards.
 *
 * Raises ValueError when the model does not provide that name, or when the
 * model's field count differs from the solver's (a model kernel indexes the
 * supplied vector by its own count, so a mismatch is refused before the
 * call: the 2026-11-09 audit, A04). The C++ "return false" contract maps
 * to an exception here so Python
 * callers see a clear error -- the CLI probes the same way but
 * tolerates the absence because it has a list of names to try.
 *
 * \param model      The model whose derived_field to call.
 * \param name       The derived field's name (e.g. "mu").
 * \param solver_obj The Python Solver instance (cast to PySolver&
 *                  internally).
 * \return An owned numpy array of shape (Nz, Ny, Nx) with the derived
 *         field's values on this rank's local slab.
 */
py::array_t<double> derived_field(const alouette::Model& model,
                                  const std::string& name,
                                  py::object solver_obj) {
  // Cast the Python Solver object back to PySolver&. Safe by
  // construction: the binding only ever receives a registered
  // Solver instance here (the .def() signature constrains the
  // argument at the Python level).
  auto& solver = solver_obj.cast<PySolver&>();
  // The 2026-11-09 audit, A04: a model indexes `us` by its OWN field count,
  // so a shorter vector is out-of-bounds (measured: a GP model reading u[1]
  // past a one-element vector, then SIGSEGV in the interpreter). Refuse the
  // mismatch here, where the vector is assembled, before the model is called.
  if (solver.solver().n_fields() != model.n_fields()) {
    throw std::invalid_argument(
        "Model.derived_field: model '" + model.name() + "' declares " +
        std::to_string(model.n_fields()) + " field(s) but the solver carries " +
        std::to_string(solver.solver().n_fields()) + " field(s)");
  }
  // CUDA state is staged to Host scratch first: Model::derived_field is a Host
  // callback and must never see a device Field. The returned array is owned.
  std::vector<alouette::Field<double>> staged;
  std::vector<std::reference_wrapper<const alouette::Field<double>>> us;
  const bool cuda = solver.solver().execution() == ExecutionKind::Cuda;
  staged.reserve(static_cast<std::size_t>(solver.solver().n_fields()));
  us.reserve(static_cast<std::size_t>(solver.solver().n_fields()));
  for (int a = 0; a < solver.solver().n_fields(); ++a) {
    if (cuda) {
      staged.emplace_back("derived staging", solver.solver().field(a).extent(0),
                          solver.solver().field(a).extent(1),
                          solver.solver().field(a).extent(2));
      staged.back().copy_from(solver.solver().field(a));
      us.push_back(std::cref(staged.back()));
    } else {
      us.push_back(std::cref(solver.solver().field(a)));
    }
  }
  const auto& f0 = solver.solver().field(0);
  alouette::Field<double> scratch(name, f0.extent(0), f0.extent(1),
                                  f0.extent(2));
  if (!model.derived_field(name, us, scratch)) {
    throw std::invalid_argument(
        "Model.derived_field: model '" + model.name() +
        "' does not provide '" + name + "'");
  }
  const std::array<int, 3> shape3 = scratch.shape3();
  // Owned copy: the scratch field is a stack local and would dangle
  // if the array wrapped it. Shape (Nz, Ny, Nx) C-order; memcpy from
  // the scratch's contiguous storage.
  py::array_t<double> out({shape3[2], shape3[1], shape3[0]});
  std::memcpy(out.mutable_data(), scratch.host_data(),
              static_cast<std::size_t>(out.size()) * sizeof(double));
  return out;
}

/**
 * \brief Register the PySolver class with pybind11 (the __init__ only).
 *        Called BEFORE bind_model so that Model::derived_field can
 *        reference PySolver. The methods are added in bind_solver.
 * \param m The pybind11 module to register the class on.
 */
void register_py_solver(py::module_& m) {
  // Register the PySolver class with the module. Called BEFORE bind_model
  // so that Model::derived_field can reference PySolver& in its signature.
  // The methods (field, set_field, gather, step, lyapunov, checkpoint)
  // are added in bind_solver via a second py::class_<PySolver>(m, "Solver")
  // chain -- pybind11 returns the existing registration when the same
  // type is bound to the same name.
  py::class_<PySolver>(
      m, "Solver",
      "A phase-field solver over a Grid, driven by a Model. One Python "
      "class over the two C++ schemes: scheme='stabilized' (default) or "
      "scheme='abm', over the two transform kinds fft='r2c' (default) "
      "or fft='c2c', and over the execution device='host' (default) or "
      "device='cuda'. Step / advance / lyapunov / save_checkpoint are "
      "COLLECTIVE: every rank must call them.\n\n"
      "Field access: on device='host', solver.field(a) returns a LIVE "
      "zero-copy numpy view of shape (Nz, Ny, Nx); writing through it "
      "changes the solver's state. On device='cuda' there is no live view: "
      "use snapshot(a) for an owned copy. set_field(a, u) scatters a global "
      "array into every rank's slab (the SAME global array on every rank). "
      "gather(a) returns the global array on rank 0, None elsewhere.\n\n"
      "Refuses (RuntimeError) until alouette.init() has been called.")
      .def(py::init([](const alouette::SpectralGrid& grid,
                       const alouette::Model& model, double dt,
                       const std::string& scheme, const std::string& fft,
                       const std::string& device, const std::string& transport,
                       py::object comm) {
             return std::make_unique<PySolver>(grid, model, dt, scheme, fft,
                                               device, transport, comm);
           }),
           py::arg("grid"), py::arg("model"), py::arg("dt"),
           py::arg("scheme") = std::string("stabilized"),
           py::arg("fft") = std::string("r2c"),
           py::arg("device") = std::string("host"),
           py::arg("transport") = std::string("staged"),
           py::arg("comm") = py::none(),
           // 1 = self, 2 = grid, 3 = model: the solver keeps the MODEL
           // alive. (This was keep_alive<1, 2> -- it kept the grid, not
           // the model; caught in the review of the third check before any
           // test depended on it.)
           py::keep_alive<1, 3>(),
           py::keep_alive<1, 9>(),  // a subcommunicator must outlive the solver
           "Construct a solver. dt must be > 0. scheme is 'stabilized' "
           "(default) or 'abm'; fft is 'r2c' (default, Hermitian half "
           "spectrum along x) or 'c2c' (full complex spectrum); device is "
           "'host' (default) or opt-in 'cuda'; transport is 'staged' "
           "(default) or 'aware' and only meaningful with device='cuda'. "
           "comm is None (MPI_COMM_WORLD) or an mpi4py communicator such as a "
           "Comm.Split result; every collective then uses that communicator. "
           "The model and comm must outlive the solver (keep_alive).");
}

/**
 * \brief Add the Solver methods (field, set_field, gather, step,
 *        lyapunov, checkpoint, ...) to the already-registered PySolver
 *        class. Uses m.attr("Solver") to get the existing class
 *        object so the type is not re-registered.
 * \param m The pybind11 module whose PySolver class gets the methods.
 */
void bind_solver(py::module_& m) {
  // PySolver was already registered by register_py_solver (which runs
  // BEFORE bind_model so that Model::derived_field can reference it).
  // Here we add the methods to the existing class. Using m.attr("Solver")
  // gets the already-registered class object; adding .def() calls to it
  // extends it without re-registering the type.
  auto cls = m.attr("Solver");
  py::class_<PySolver>(cls)
      // -- introspection -------------------------------------------------
      .def("n_fields",
           [](const PySolver& s) { return s.solver().n_fields(); },
           "Total field count.")
      .def("execution",
           [](const PySolver& s) {
             return s.solver().execution() == ExecutionKind::Cuda ? "cuda" : "host";
           },
           "The resolved execution device: 'host' (default) or 'cuda'.")
      .def("time", [](const PySolver& s) { return s.solver().time(); },
           "Current physical time.")
      .def("dt", [](const PySolver& s) { return s.solver().dt(); },
           "Current time step.")
      .def("set_dt",
           [](PySolver& s, double dt) { s.solver().set_dt(dt); },
           py::arg("dt"), "Change the time step between calls to step().")
      .def("substeps",
           [](const PySolver& s) { return s.solver().substeps(); })
      .def("set_substeps",
           [](PySolver& s, int n) { s.solver().set_substeps(n); },
           py::arg("n"),
           "Number of internal updates per step() (1 means off).")
      .def("dealiasing",
           [](const PySolver& s) { return s.solver().dealiasing(); })
      .def("set_dealiasing",
           [](PySolver& s, bool on) { s.solver().set_dealiasing(on); },
           py::arg("on"))
      .def("local_x0", [](const PySolver& s) { return s.solver().local_x0(); })
      .def("local_y0", [](const PySolver& s) { return s.solver().local_y0(); })
      .def("local_z0", [](const PySolver& s) { return s.solver().local_z0(); })
      .def("workload_report", &workload_report_dict,
           "Source-derived, reproducible accounting of this solver's OWN "
           "storage and transforms, as a dict. Per-rank fields describe this "
           "rank. It is a preflight, not a timing. Excludes heFFTe "
           "plans/workspace, MPI buffers, allocator overhead, "
           "output/checkpoint staging and model-owned storage.")
      // -- field access --------------------------------------------------
      .def("field", &field_view, py::arg("a"),
           py::keep_alive<0, 1>(),  // the view (return) keeps self (solver) alive
           "LIVE zero-copy numpy view of field `a`, shape (Nz, Ny, Nx) "
           "C-order. HOST only: writing through the view changes the solver's "
           "state. The view cannot outlive the solver. A CUDA solver refuses "
           "this call; use snapshot(a).")
      .def("snapshot", &snapshot_field, py::arg("a"),
           "COLLECTIVE index validation. OWNED numpy copy of field `a`, shape "
           "(Nz, Ny, Nx) C-contiguous float64, valid on Host and CUDA. "
           "Mutating the result never changes the solver; on CUDA the values "
           "are staged from device storage.")
      .def("set_field", &set_field, py::arg("a"), py::arg("u"),
           "Scatter a global array (shape (Nz, Ny, Nx), dtype float64) "
           "into every rank's local slab -- the same convention as "
           "field() and gather(), so set_field(a, gather(a)) round-trips. "
           "The SAME array must be passed on every rank; no rank branch "
           "in the common path. Refuses with both shapes named if the "
           "input does not match the global grid, and with the actual "
           "rank named if the input is not 3-D (checked before any shape "
           "access).")
      .def("set_field_local", &set_field_local, py::arg("a"), py::arg("u"),
           "COLLECTIVE validation, local copy. Scatter THIS rank's own "
           "slab, shaped (lnz, lny, lnx) as field(a) returns it, without "
           "replicating the global array on every rank. Index/shape "
           "refusals are coordinated across the solver's communicator; "
           "the field is untouched on refusal.")
      .def("gather", &gather_field, py::arg("a"),
           "COLLECTIVE. Returns the global array on rank 0, None "
           "elsewhere. Index and root-allocation failures are "
           "coordinated before any payload is sent; rank 0 must hold the "
           "global array.")
      // -- time integration ----------------------------------------------
      .def("step", [](PySolver& s) { s.solver().step(); },
           "Advance one step. COLLECTIVE.")
      .def("advance",
           [](PySolver& s, double h, double t) { s.solver().advance(h, t); },
           py::arg("h"), py::arg("t"),
           "One update of size h at physical time t. COLLECTIVE.")
      .def("set_predictor_order",
           [](PySolver& s, int order) {
             abm_ref(s.solver()).set_predictor_order(order);
           },
           py::arg("order"), "Set the ABM predictor order (1..5).")
      .def("predictor_order",
           [](const PySolver& s) {
             return abm_ref(s.solver()).predictor_order();
           },
           "Requested ABM predictor order.")
      .def("set_corrector_order",
           [](PySolver& s, int order) {
             abm_ref(s.solver()).set_corrector_order(order);
           },
           py::arg("order"), "Set the ABM corrector order (1..5).")
      .def("corrector_order",
           [](const PySolver& s) {
             return abm_ref(s.solver()).corrector_order();
           },
           "Requested ABM corrector order.")
      .def("set_corrector_steps",
           [](PySolver& s, int steps) {
             abm_ref(s.solver()).set_corrector_steps(steps);
           },
           py::arg("steps"), "Set the number of ABM corrector iterations.")
      .def("corrector_steps",
           [](const PySolver& s) {
             return abm_ref(s.solver()).corrector_steps();
           },
           "Number of ABM corrector iterations per substep.")
      .def("lyapunov",
           [](PySolver& s) { return s.solver().lyapunov(); },
           "The declared Helmholtz free energy (or the model's chosen "
           "Lyapunov). COLLECTIVE: every rank must call it, including "
           "idle ranks. Calling on a subset deadlocks.")
      // -- checkpoint ---------------------------------------------------
      .def("save_checkpoint",
           [](const PySolver& s, const std::string& path) {
             s.solver().save_checkpoint(path);
           },
           py::arg("path"),
           "COLLECTIVE. Write the full solver state to an HDF5 file "
           "(parallel HDF5). Cross-np restartable: a file written on N "
           "ranks restarts on any N.")
      .def("load_checkpoint",
           [](PySolver& s, const std::string& path, bool allow_timestep_change,
              bool allow_history_reset, bool allow_unverified_integration) {
             CheckpointRestartOptions options;
             options.allow_timestep_change = allow_timestep_change;
             options.allow_history_reset = allow_history_reset;
             options.allow_unverified_integration = allow_unverified_integration;
             const auto info = s.solver().load_checkpoint(path, options);
             py::dict report;
             report["timestep_changed"] = info.timestep_changed;
             report["history_reset"] = info.history_reset;
             report["integration_unverified"] = info.integration_unverified;
             report["stored_scheme"] = info.integration.scheme;
             report["stored_filter"] = info.integration.filter;
             report["stored_dt"] = info.integration.dt;
             report["stored_substeps"] = info.integration.substeps;
             report["stored_predictor_order"] = info.integration.predictor_order;
             report["stored_corrector_order"] = info.integration.corrector_order;
             report["stored_corrector_steps"] = info.integration.corrector_steps;
             report["stored_history"] = info.integration.history;
             return report;
           },
           py::arg("path"), py::kw_only(),
           py::arg("allow_timestep_change") = false,
           py::arg("allow_history_reset") = false,
           py::arg("allow_unverified_integration") = false,
           "COLLECTIVE. Strict restore; return stored settings and accepted-change flags. "
           "Timestep changes, ABM history reset and unverified legacy numerical metadata "
           "need separate explicit permissions. Never bypasses physics/scheme/filter checks.")
      .def("run_manifest", [](PySolver& s, const py::object& context) {
             const auto json = py::module_::import("json");
             const std::string text = context.is_none() ? "{}" :
                 json.attr("dumps")(context).cast<std::string>();
             return json.attr("loads")(s.solver().run_manifest(text));
           }, py::arg("context") = py::none(),
           "COLLECTIVE. Resolved configuration snapshot as a dict; context is caller-supplied.")
      .def("write_run_manifest", [](PySolver& s, const std::string& path,
                                    const py::object& context) {
             const std::string text = context.is_none() ? "{}" :
                 py::module_::import("json").attr("dumps")(context).cast<std::string>();
             s.solver().write_run_manifest(path, text);
           }, py::arg("path"), py::arg("context") = py::none(),
           "COLLECTIVE. Atomically write resolved configuration JSON on communicator rank zero.")
      // -- model access (for derived_field) ------------------------------
      .def("model", [](const PySolver& s) -> const alouette::Model& {
             return s.model();
           }, py::return_value_policy::reference,
           "The borrowed model (read-only).");
}

}  // namespace python
}  // namespace alouette
