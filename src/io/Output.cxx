// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Output.cxx
 * \brief OutputSeries: the user-facing snapshot API.
 * \author Tommaso Barani
 *
 * Describes WHAT to save; the writer decides the layout. It creates the
 * directory, names frames from the label with zero padding (so lexicographic
 * order is chronological), writes several labelled arrays into ONE frame, keeps
 * one .pvd collector, and picks .vti (np == 1) versus a .pvti mosaic (np > 1)
 * by itself.
 *
 * F07 (docs/CODE_AUDIT_2026-10-18.md): the constructor's rank-0-only
 * `create_directories` and `write()`'s per-rank derived-refresh verdicts are
 * PRE-collective validations whose failure can be rank-local (a bad `--out`
 * at np > 1 is a user-reachable hang: rank 0 refuses, its peers block in the
 * barrier/exchange). Both are collected into `core::collective_failure`
 * BEFORE the collective; every rank then throws the first failing rank's
 * message. The argument checks that precede the constructor's gate stay
 * LOCAL deliberately: a caller passing different arguments to different
 * ranks has broken the SPMD contract itself (the recorded boundary).
 *
 * `output_grid` is the only supported way to build the OutputGrid: it takes the
 * SOLVER's grid, not the caller's, because the integrator works on a copy and
 * the caller's SpectralGrid carries no decomposition information.
 */
#include "alouette/io/Output.h"

#include "alouette/core/Collective.h"
#include "alouette/io/pvti.h"
#include "alouette/io/vti.h"

#include <mpi.h>

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {

namespace {

// The house's opaque-communicator convention: `nullptr` means a single-rank
// run on MPI_COMM_WORLD. Recomputed wherever the F07 gate needs a communicator;
// reinterpreting because this is the documented void* <-> MPI_Comm boundary
// (keeps mpi.h out of the public headers).
MPI_Comm as_comm(void* mpi_comm) {
  return (mpi_comm == nullptr) ? MPI_COMM_WORLD
                               : reinterpret_cast<MPI_Comm>(mpi_comm);
}

// Zero-padded frame index so lexicographic order == chronological order.
std::string frame_stem(const std::string& label, int frame) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "_%06d", frame);
  return label + buf;
}

}  // namespace

OutputGrid output_grid(const SpectralGrid2D& grid) {
  OutputGrid g;
  g.global_nx = grid.Nx;
  g.global_ny = grid.Ny;
  g.global_nz = grid.Nz;
  g.lx = grid.Lx;
  g.ly = grid.Ly;
  g.lz = grid.Lz;
  g.origin_x = 0.0;
  g.origin_y = 0.0;
  g.origin_z = 0.0;
  g.local_x0 = grid.ox0;
  g.local_y0 = grid.oy0;
  g.local_z0 = grid.oz0;
  return g;
}

OutputSeries::OutputSeries(std::string directory, std::string label,
                           OutputGrid grid, void* mpi_comm)
    : directory_(std::move(directory)),
      label_(std::move(label)),
      grid_(grid),
      mpi_comm_(mpi_comm) {
  if (grid_.global_nx <= 0 || grid_.global_ny <= 0) {
    throw std::invalid_argument("OutputSeries: global extents must be positive");
  }
  if (grid_.lx <= 0.0 || grid_.ly <= 0.0) {
    throw std::invalid_argument("OutputSeries: domain lengths must be positive");
  }
  if (label_.empty()) {
    throw std::invalid_argument("OutputSeries: label must not be empty");
  }
  if (directory_.empty()) {
    throw std::invalid_argument("OutputSeries: directory must not be empty");
  }

  MPI_Comm comm = as_comm(mpi_comm_);
  MPI_Comm_rank(comm, &rank_);
  MPI_Comm_size(comm, &np_);

  // Rank 0 creates the directory, then everyone proceeds: a barrier keeps a
  // rank from trying to open its piece before the directory exists.
  //
  // F07 (docs/CODE_AUDIT_2026-10-18.md): the mkdir is rank-0-ONLY and its
  // failure is filesystem-dependent, so it used to be rank-local -- rank 0
  // threw while its peers walked straight into the barrier below and blocked
  // (a bad --out at np > 1 is a user-reachable hang). The verdict is
  // collected BEFORE the barrier: rank 0 records its message, every rank
  // calls the same gate, and when anyone failed ALL of them throw the
  // identical `std::runtime_error` carrying rank 0's `"rank 0: ..."` message.
  bool local_ok = true;
  std::string local_message;
  if (rank_ == 0) {
    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);
    if (ec) {
      local_ok = false;
      local_message = "OutputSeries: cannot create " + directory_ + ": " +
                      ec.message();
    }
  }
  const std::string failure =
      core::collective_failure(local_ok, local_message,
                               reinterpret_cast<void*>(comm));
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
  MPI_Barrier(comm);

  if (rank_ == 0) {
    pvd_ = std::make_unique<PvdWriter>(collector_path());
  }
}

OutputSeries::~OutputSeries() = default;
OutputSeries::OutputSeries(OutputSeries&&) noexcept = default;
OutputSeries& OutputSeries::operator=(OutputSeries&&) noexcept = default;

OutputSeries& OutputSeries::add(const std::string& name,
                                const Field<double>& field) {
  if (name.empty()) {
    throw std::invalid_argument("OutputSeries::add: field name must not be empty");
  }
  if (field.extent(0) <= 0 || field.extent(1) <= 0) {
    throw std::invalid_argument(
        "OutputSeries::add: refusing to register an empty field (this rank "
        "owns no cells)");
  }
  for (const NamedField& f : fields_) {
    if (f.name == name) {
      throw std::invalid_argument("OutputSeries::add: duplicate field name '" +
                                  name + "'");
    }
    if (f.data->extent(0) != field.extent(0) ||
        f.data->extent(1) != field.extent(1)) {
      throw std::invalid_argument(
          "OutputSeries::add: all fields must share the same extents");
    }
  }
  fields_.push_back({name, &field});
  return *this;
}

OutputSeries& OutputSeries::add_derived(const std::string& name,
                                        FieldProvider provider) {
  if (name.empty()) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: field name must not be empty");
  }
  if (!provider) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: provider must not be empty");
  }
  if (fields_.empty()) {
    // The extents come from an ordinary field: every frame must have the same
    // shape, and a computed field cannot be asked what shape it wants without
    // being handed a buffer of some shape to write into.
    throw std::invalid_argument(
        "OutputSeries::add_derived: register at least one ordinary field with "
        "add() first, so the frame's extents are known");
  }
  for (const NamedField& f : fields_) {
    if (f.name == name) {
      throw std::invalid_argument("OutputSeries::add_derived: duplicate field "
                                  "name '" + name + "'");
    }
  }
  const Field<double>& like = *fields_.front().data;
  auto buf = std::make_unique<Field<double>>(name, like.extent(0),
                                             like.extent(1), like.extent(2));
  // Register the pointer to the Field, not to the unique_ptr: the Field object
  // stays put when the vectors reallocate or the series is moved, so the
  // writer's borrowed pointer stays valid.
  fields_.push_back({name, buf.get()});
  derived_.push_back({name, std::move(buf), std::move(provider)});
  return *this;
}

OutputSeries& OutputSeries::add_derived(const std::string& name,
                                        const Model& model,
                                        const ConstFields& u) {
  if (name.empty()) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: field name must not be empty");
  }
  if (fields_.empty()) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: register at least one ordinary field with "
        "add() first, so the frame's extents are known");
  }
  // Probe with a REAL buffer of the frame's shape, before anything is
  // registered. Asking the model whether it answers to this name is the only
  // way to refuse now rather than discover it inside the first write() -- by
  // which point the run is already going and the frames carry an empty array,
  // which in ParaView looks like a field of zeros.
  const Field<double>& like = *fields_.front().data;
  Field<double> probe("probe", like.extent(0), like.extent(1), like.extent(2));
  if (!model.derived_field(name, u, probe)) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: the model '" + model.name() +
        "' does not provide the derived field '" + name + "'");
  }
  return add_derived(name, [&model, &u, name](Field<double>& out) {
    return model.derived_field(name, u, out);
  });
}

std::string OutputSeries::collector_path() const {
  return directory_ + "/" + label_ + ".pvd";
}

std::string OutputSeries::frame_path(int frame) const {
  return directory_ + "/" + frame_stem(label_, frame) +
         (np_ == 1 ? ".vti" : ".pvti");
}

void OutputSeries::write() { write(static_cast<double>(frame_)); }

void OutputSeries::write(double time) {
  if (fields_.empty()) {
    throw std::runtime_error(
        "OutputSeries::write: no fields registered; call add() first");
  }
  // Refresh every computed field FIRST. This is the whole reason the series
  // owns these buffers: a caller-owned one can go stale between writes, and a
  // stale array looks exactly like a physical one.
  //
  // F07 (docs/CODE_AUDIT_2026-10-18.md): the providers run per rank and
  // return a data-dependent Boolean, so one rank's `false` used to unwind
  // while its peers walked into the writer's collective halo exchange. Each
  // entry's verdict is collected BEFORE the writer is entered: when any rank
  // refused, EVERY rank -- the ranks whose provider returned true included --
  // throws the first failing rank's message. The per-entry placement also
  // makes the refusal's CALL sequence uniform: the remaining providers are
  // not called on any rank (pre-fix, the failing rank alone skipped them).
  MPI_Comm comm = as_comm(mpi_comm_);
  for (const DerivedEntry& d : derived_) {
    const bool local_ok = d.provider(*d.buf);
    std::string local_message;
    if (!local_ok) {
      local_message = "OutputSeries::write: the derived field '" + d.name +
                      "' is no longer provided; the model or the field layout "
                      "changed under the series";
    }
    const std::string failure =
        core::collective_failure(local_ok, local_message,
                                 reinterpret_cast<void*>(comm));
    if (!failure.empty()) {
      throw std::runtime_error(failure);
    }
  }

  const std::string stem = frame_stem(label_, frame_);

  if (np_ == 1) {
    write_vti_slab_arrays(directory_ + "/" + stem + ".vti", fields_,
                          grid_.global_nx, grid_.global_ny, grid_.global_nz,
                          grid_.local_x0, grid_.local_y0, grid_.local_z0,
                          grid_.origin_x, grid_.origin_y, grid_.origin_z,
                          grid_.dx(), grid_.dy(), grid_.dz());
  } else {
    write_pvti_mosaic(directory_ + "/" + stem + ".pvti", stem, fields_,
                      grid_.global_nx, grid_.global_ny, grid_.global_nz,
                      grid_.local_x0, grid_.local_y0, grid_.local_z0,
                      grid_.origin_x, grid_.origin_y, grid_.origin_z,
                      grid_.dx(), grid_.dy(), grid_.dz(), mpi_comm_);
  }

  if (rank_ == 0) {
    pvd_->append(time, stem + (np_ == 1 ? ".vti" : ".pvti"));
  }
  ++frame_;
}

}  // namespace alouette
