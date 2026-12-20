// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 Tommaso Barani
/**
 * \file Output.cxx
 * \brief OutputSeries: the user-facing snapshot API.
 * \author Tommaso Barani
 */
#include "alouette/io/Output.h"

#include "alouette/core/Collective.h"
#include "../core/MpiComm.h"
#include "alouette/io/pvti.h"
#include "alouette/io/vti.h"
#include "alouette/io/xdmf.h"

#include <mpi.h>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace alouette {

namespace {

// The house's opaque-communicator convention: `nullptr` means a single-rank
// run on MPI_COMM_WORLD. Keeps mpi.h out of the public headers.
MPI_Comm as_comm(void* mpi_comm) {
  return core::to_mpi_comm(mpi_comm);
}

// Zero-padded frame index so lexicographic order == chronological order.
std::string frame_stem(const std::string& label, int frame) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "_%06d", frame);
  return label + buf;
}

}  // namespace

OutputFormat parse_output_format(const std::string& text, const char* option) {
  if (text == "ascii") return OutputFormat::VtiAscii;
  if (text == "binary") return OutputFormat::VtiBinary;
  if (text == "hdf5") return OutputFormat::Hdf5Xdmf;
  throw std::invalid_argument("unknown " + std::string(option) + " value '" +
                              text + "' (expected ascii, binary, or hdf5)");
}

std::string output_format_name(OutputFormat format) {
  switch (format) {
    case OutputFormat::VtiAscii:
      return "ascii";
    case OutputFormat::VtiBinary:
      return "binary";
    case OutputFormat::Hdf5Xdmf:
      return "hdf5";
  }
  throw std::invalid_argument("unknown output format enum value " +
                              std::to_string(static_cast<int>(format)));
}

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

OutputGrid output_grid(const core::BoundaryGrid& grid) {
  OutputGrid g;
  g.global_nx = grid.nx();
  g.global_ny = grid.ny();
  g.global_nz = 1;
  g.lx = grid.lx();
  g.ly = grid.ly();
  g.lz = 1.0;
  // Cell-centred samples: the .vti point at global index (i, j) is the centre
  // of cell (i, j), half a cell inside the faces.
  g.origin_x = grid.x_origin() + 0.5 * grid.hx();
  g.origin_y = grid.y_origin() + 0.5 * grid.hy();
  g.origin_z = 0.0;
  g.local_x0 = 0;
  g.local_y0 = grid.local_y0();
  g.local_z0 = 0;
  return g;
}

OutputSeries::OutputSeries(std::string directory, std::string label,
                           OutputGrid grid, void* mpi_comm)
    : OutputSeries(std::move(directory), std::move(label), grid, mpi_comm,
                   OutputFormat::VtiAscii, false,
                   std::numeric_limits<double>::quiet_NaN()) {}

OutputSeries::OutputSeries(std::string directory, std::string label,
                           OutputGrid grid, void* mpi_comm,
                           OutputFormat format, bool append,
                           double restart_time)
    : directory_(std::move(directory)),
      label_(std::move(label)),
      grid_(grid),
      mpi_comm_(mpi_comm),
      format_(format),
      append_(append),
      restart_time_(restart_time) {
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
                               core::from_mpi_comm(comm));
  if (!failure.empty()) {
    throw std::runtime_error(failure);
  }
  MPI_Barrier(comm);

  bool collector_ok = true;
  std::string collector_message;
  if (rank_ == 0) {
    try {
      if (format_ == OutputFormat::Hdf5Xdmf) {
        xdmf_ = std::make_unique<XdmfWriter>(collector_path(), grid_, append_,
                                             restart_time_);
        if (append_) {
          frame_ = xdmf_->next_frame_index();
        }
      } else {
        pvd_ = std::make_unique<PvdWriter>(collector_path(), append_,
                                           restart_time_);
        if (append_) {
          frame_ = pvd_->next_frame_index();
        }
      }
    } catch (const std::exception& e) {
      collector_ok = false;
      collector_message = e.what();
    }
  }
  const std::string collector_failure =
      core::collective_failure(collector_ok, collector_message,
                               core::from_mpi_comm(comm));
  if (!collector_failure.empty()) {
    throw std::runtime_error(collector_failure);
  }
  if (append_) {
    MPI_Bcast(&frame_, 1, MPI_INT, 0, comm);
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
        f.data->extent(1) != field.extent(1) ||
        f.data->extent(2) != field.extent(2)) {
      throw std::invalid_argument(
          "OutputSeries::add: all fields must share the same extents");
    }
  }
  if (field.residency() == FieldResidency::Cuda) {
    const auto [nx, ny, nz] = field.shape3();
    for (const auto& entry : staged_) {
      if (entry.source == &field) {
        fields_.push_back({name, entry.host.get()});
        return *this;
      }
    }
    auto host = std::make_unique<Field<double>>(name, nx, ny, nz);
    staged_.push_back({&field, std::move(host)});
    fields_.push_back({name, staged_.back().host.get()});
  } else {
    fields_.push_back({name, &field});
  }
  return *this;
}

std::size_t OutputSeries::staging_bytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& entry : staged_) bytes += entry.host->size() * sizeof(double);
  return bytes;
}

ConstFields OutputSeries::host_inputs(const ConstFields& inputs, bool refresh) const {
  ConstFields views;
  views.reserve(inputs.size());
  for (const auto& ref : inputs) {
    const auto& field = ref.get();
    if (field.residency() == FieldResidency::Host) {
      views.emplace_back(field);
      continue;
    }
    bool found = false;
    for (const auto& entry : staged_) {
      if (entry.source != &field) continue;
      if (refresh) entry.host->copy_from(field);
      views.emplace_back(*entry.host);
      found = true;
      break;
    }
    if (!found) throw std::invalid_argument("OutputSeries: derived CUDA input must be registered by add()");
  }
  return views;
}

OutputSeries& OutputSeries::add_derived(const std::string& name, const ConstFields& inputs,
                                        StagedFieldProvider provider) {
  if (!provider) throw std::invalid_argument("OutputSeries::add_derived: provider must not be empty");
  return add_derived(name, [views = host_inputs(inputs, false), provider = std::move(provider)]
                     (Field<double>& out) { return provider(views, out); });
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
  // The 2026-11-09 audit, A04: the model indexes `u` by its OWN field count.
  // Handing it a shorter vector is undefined behaviour (measured: a GP model
  // with a one-field vector read past the end and segfaulted), so the count
  // is compared HERE, before the probe below calls into the model.
  if (static_cast<int>(u.size()) != model.n_fields()) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: the model '" + model.name() +
        "' declares " + std::to_string(model.n_fields()) +
        " field(s) but the supplied vector carries " +
        std::to_string(u.size()) + " field(s)");
  }
  // Probe with a REAL buffer of the frame's shape, before anything is
  // registered. Asking the model whether it answers to this name is the only
  // way to refuse now rather than discover it inside the first write() -- by
  // which point the run is already going and the frames carry an empty array,
  // which in ParaView looks like a field of zeros.
  const Field<double>& like = *fields_.front().data;
  // A model kernel indexes every supplied field by this rank's local
  // (i, j, k): a field with a different slab would be silently misindexed
  // across ranks, so the extents must match the frame's too.
  for (std::size_t a = 0; a < u.size(); ++a) {
    const Field<double>& f = u[a].get();
    if (f.extent(0) != like.extent(0) || f.extent(1) != like.extent(1) ||
        f.extent(2) != like.extent(2)) {
      throw std::invalid_argument(
          "OutputSeries::add_derived: field " + std::to_string(a) +
          " has local shape (" + std::to_string(f.extent(0)) + ", " +
          std::to_string(f.extent(1)) + ", " + std::to_string(f.extent(2)) +
          ") but the frame's shape is (" + std::to_string(like.extent(0)) +
          ", " + std::to_string(like.extent(1)) + ", " +
          std::to_string(like.extent(2)) + ")");
    }
  }
  Field<double> probe("probe", like.extent(0), like.extent(1), like.extent(2));
  auto views = host_inputs(u, true);
  if (!model.derived_field(name, views, probe)) {
    throw std::invalid_argument(
        "OutputSeries::add_derived: the model '" + model.name() +
        "' does not provide the derived field '" + name + "'");
  }
  return add_derived(name, [&model, views = std::move(views), name](Field<double>& out) {
    return model.derived_field(name, views, out);
  });
}

std::string OutputSeries::collector_path() const {
  return directory_ + "/" + label_ +
         (format_ == OutputFormat::Hdf5Xdmf ? ".xmf" : ".pvd");
}

std::string OutputSeries::frame_path(int frame) const {
  if (format_ == OutputFormat::Hdf5Xdmf) {
    return directory_ + "/" + frame_stem(label_, frame) + ".h5";
  }
  return directory_ + "/" + frame_stem(label_, frame) +
         (np_ == 1 ? ".vti" : ".pvti");
}

void OutputSeries::write() { write(static_cast<double>(frame_)); }

void OutputSeries::write(double time) {
  MPI_Comm comm = as_comm(mpi_comm_);
  auto stage = [&] {
    if (fields_.empty()) {
      throw std::runtime_error(
          "OutputSeries::write: no fields registered; call add() first");
    }
    for (const auto& entry : staged_) entry.host->copy_from(*entry.source);
  };
  // Sanctioned opaque boundary: refuse a local staging error before halo exchange.
  if (np_ > 1)
    core::collective_guard(core::from_mpi_comm(comm), "snapshot staging", stage);
  else stage();
  // Refresh every computed field FIRST. This is the whole reason the series
  // owns these buffers: a caller-owned one can go stale between writes, and a
  // stale array looks exactly like a physical one.
  //
  // F07 (the 2026-10-18 audit): the providers run per rank and
  // return a data-dependent Boolean, so one rank's `false` used to unwind
  // while its peers walked into the writer's collective halo exchange. Each
  // entry's verdict is collected BEFORE the writer is entered: when any rank
  // refused, EVERY rank -- the ranks whose provider returned true included --
  // throws the first failing rank's message. The per-entry placement also
  // makes the refusal's CALL sequence uniform: the remaining providers are
  // not called on any rank (pre-fix, the failing rank alone skipped them).
  for (const DerivedEntry& d : derived_) {
    // The 2026-11-09 audit, A03: a provider that THROWS (a C++ callable, a
    // Python callback raising, or a non-boolean return whose bool cast
    // throws) used to unwind this rank alone while its peers entered the
    // writer's collective halo exchange. The catch is INSIDE this per-entry
    // loop so the message names the derived field, and the verdict is
    // reduced exactly like the `false` return below (F07's mechanism).
    bool local_ok = true;
    std::string local_message;
    try {
      local_ok = d.provider(*d.buf);
      if (!local_ok) {
        local_message = "OutputSeries::write: the derived field '" + d.name +
                        "' is no longer provided; the model or the field "
                        "layout changed under the series";
      }
    } catch (const std::exception& error) {
      local_ok = false;
      local_message = "OutputSeries::write: the derived field '" + d.name +
                      "' threw: " + error.what();
    }
    const std::string failure =
        core::collective_failure(local_ok, local_message,
                                 core::from_mpi_comm(comm));
    if (!failure.empty()) {
      throw std::runtime_error(failure);
    }
  }

  const std::string stem = frame_stem(label_, frame_);

  if (format_ == OutputFormat::Hdf5Xdmf) {
    const std::string h5_name = stem + ".h5";
    write_hdf5_snapshot(directory_ + "/" + h5_name, grid_, mpi_comm_, fields_);
    if (rank_ == 0) {
      std::vector<std::string> names;
      names.reserve(fields_.size());
      for (const NamedField& f : fields_) {
        names.push_back(f.name);
      }
      xdmf_->append(time, h5_name, names);
    }
  } else {
    const VtiEncoding enc = (format_ == OutputFormat::VtiBinary)
                                ? VtiEncoding::Binary
                                : VtiEncoding::Ascii;
    if (np_ == 1) {
      write_vti_slab_arrays(directory_ + "/" + stem + ".vti", fields_,
                            grid_.global_nx, grid_.global_ny, grid_.global_nz,
                            grid_.local_x0, grid_.local_y0, grid_.local_z0,
                            grid_.origin_x, grid_.origin_y, grid_.origin_z,
                            grid_.dx(), grid_.dy(), grid_.dz(), enc);
    } else {
      write_pvti_mosaic(directory_ + "/" + stem + ".pvti", stem, fields_,
                        grid_.global_nx, grid_.global_ny, grid_.global_nz,
                        grid_.local_x0, grid_.local_y0, grid_.local_z0,
                        grid_.origin_x, grid_.origin_y, grid_.origin_z,
                        grid_.dx(), grid_.dy(), grid_.dz(), mpi_comm_, enc);
    }
    if (rank_ == 0) {
      pvd_->append(time, stem + (np_ == 1 ? ".vti" : ".pvti"));
    }
  }
  ++frame_;
}

}  // namespace alouette
